#include "core/pipeline/coccl_pipeline_layout.h"

#include "checks.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

// The layout kernels only use plain kernel launch + cudaGetLastError, so the
// original CUDA 12.4 floor is unnecessary on HIP.
#if !defined(__HIP_PLATFORM_AMD__) && CUDART_VERSION < 12040
#error "COCCL pipeline layout kernels require CUDA Toolkit 12.4 or newer"
#endif

namespace {

constexpr int kLayoutThreads = 256;
constexpr unsigned int kMaxLayoutBlocks = 32 * 1024;
constexpr size_t kTargetBytesPerBlock = 32 * 1024;
constexpr unsigned int kMaxGridY = 65535;
constexpr size_t kLayoutKernelCrossoverBytes = 128ULL << 20;

template <typename CopyType, int Unroll>
struct LayoutRowCopier {
  __device__ __forceinline__ static void copy(
      const CopyType* __restrict__ source,
      CopyType* __restrict__ destination, size_t elementsPerChunk) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t element =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t unrolledOffset = (Unroll - 1) * stride;
    for (; element < elementsPerChunk &&
           unrolledOffset < elementsPerChunk - element;
         element += (size_t)Unroll * stride) {
#pragma unroll
      for (int i = 0; i < Unroll; ++i) {
        destination[element + (size_t)i * stride] =
            source[element + (size_t)i * stride];
      }
    }
    for (; element < elementsPerChunk; element += stride) {
      destination[element] = source[element];
    }
  }
};

template <typename CopyType>
struct LayoutRowCopier<CopyType, 1> {
  __device__ __forceinline__ static void copy(
      const CopyType* __restrict__ source,
      CopyType* __restrict__ destination, size_t elementsPerChunk) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t element =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         element < elementsPerChunk; element += stride) {
      destination[element] = source[element];
    }
  }
};

template <typename CopyType>
__device__ __forceinline__ void copyLayoutRow(
    const CopyType* __restrict__ source, CopyType* __restrict__ destination,
    size_t elementsPerChunk) {
  constexpr int kUnroll =
      kTargetBytesPerBlock / (kLayoutThreads * sizeof(CopyType));
  LayoutRowCopier<CopyType, kUnroll>::copy(source, destination,
                                            elementsPerChunk);
}

template <typename CopyType, bool Swizzle>
__global__ __launch_bounds__(kLayoutThreads) void packSliceKernel(
    const unsigned char* __restrict__ source, size_t sourcePitchBytes,
    unsigned char* __restrict__ destination, size_t sliceBytes,
    size_t chunkCount, int nNodes, int ranksPerNode,
    const int* __restrict__ chunkPosition) {
  const size_t elementsPerChunk = sliceBytes / sizeof(CopyType);
  for (size_t sourceChunk = blockIdx.y; sourceChunk < chunkCount;
       sourceChunk += gridDim.y) {
    const size_t destinationChunk = chunkPosition != nullptr
        ? (size_t)chunkPosition[sourceChunk]
        : (Swizzle
              ? (sourceChunk % (size_t)ranksPerNode) * (size_t)nNodes +
                    sourceChunk / (size_t)ranksPerNode
              : sourceChunk);
    const CopyType* __restrict__ sourceRow =
        reinterpret_cast<const CopyType*>(
            source + sourceChunk * sourcePitchBytes);
    CopyType* __restrict__ destinationRow = reinterpret_cast<CopyType*>(
        destination + destinationChunk * sliceBytes);
    copyLayoutRow(sourceRow, destinationRow, elementsPerChunk);
  }
}

template <typename CopyType, bool HierarchicalAllGather>
__global__ __launch_bounds__(kLayoutThreads) void unpackSliceKernel(
    const unsigned char* __restrict__ source,
    unsigned char* __restrict__ destination, size_t destinationPitchBytes,
    size_t sliceBytes, size_t chunkCount, int nNodes, int ranksPerNode,
    const int* __restrict__ chunkOwner) {
  const size_t elementsPerChunk = sliceBytes / sizeof(CopyType);
  for (size_t sourceChunk = blockIdx.y; sourceChunk < chunkCount;
       sourceChunk += gridDim.y) {
    const size_t destinationChunk = chunkOwner != nullptr
        ? (size_t)chunkOwner[sourceChunk]
        : (HierarchicalAllGather
              ? (sourceChunk % (size_t)nNodes) * (size_t)ranksPerNode +
                    sourceChunk / (size_t)nNodes
              : sourceChunk);
    const CopyType* __restrict__ sourceRow = reinterpret_cast<const CopyType*>(
        source + sourceChunk * sliceBytes);
    CopyType* __restrict__ destinationRow = reinterpret_cast<CopyType*>(
        destination + destinationChunk * destinationPitchBytes);
    copyLayoutRow(sourceRow, destinationRow, elementsPerChunk);
  }
}

template <typename CopyType>
__global__ __launch_bounds__(kLayoutThreads) void expandFramesKernel(
    const unsigned char* __restrict__ source, size_t sourcePitchBytes,
    unsigned char* __restrict__ destination, size_t destinationPitchBytes,
    size_t copyBytes, size_t frameCount) {
  const size_t elementsPerFrame = copyBytes / sizeof(CopyType);
  for (size_t frame = blockIdx.y; frame < frameCount; frame += gridDim.y) {
    const CopyType* __restrict__ sourceRow = reinterpret_cast<const CopyType*>(
        source + frame * sourcePitchBytes);
    CopyType* __restrict__ destinationRow = reinterpret_cast<CopyType*>(
        destination + frame * destinationPitchBytes);
    copyLayoutRow(sourceRow, destinationRow, elementsPerFrame);
  }
}

template <typename CopyType>
dim3 layoutGrid(size_t sliceBytes, size_t chunkCount) {
  const size_t elementsPerChunk = sliceBytes / sizeof(CopyType);
  const size_t neededBlocks =
      (elementsPerChunk + kLayoutThreads - 1) / kLayoutThreads;
  const size_t targetBlocks =
      (sliceBytes + kTargetBytesPerBlock - 1) / kTargetBytesPerBlock;
  const unsigned int gridY = static_cast<unsigned int>(
      chunkCount < kMaxGridY ? chunkCount : kMaxGridY);
  unsigned int blocksPerRow = kMaxLayoutBlocks / gridY;
  if (blocksPerRow == 0) blocksPerRow = 1;
  if (neededBlocks < blocksPerRow) {
    blocksPerRow = static_cast<unsigned int>(neededBlocks);
  }
  if (targetBlocks < blocksPerRow) {
    blocksPerRow = static_cast<unsigned int>(targetBlocks);
  }
  return dim3(blocksPerRow == 0 ? 1 : blocksPerRow, gridY, 1);
}

template <typename CopyType, bool Swizzle>
ncclResult_t launchPackTyped(const void* source, size_t sourcePitchBytes,
                             void* destination, size_t sliceBytes,
                             size_t chunkCount, int nNodes,
                             int ranksPerNode, const int* chunkPosition,
                             cudaStream_t stream) {
  packSliceKernel<CopyType, Swizzle>
      <<<layoutGrid<CopyType>(sliceBytes, chunkCount), kLayoutThreads, 0,
         stream>>>(
      static_cast<const unsigned char*>(source), sourcePitchBytes,
      static_cast<unsigned char*>(destination), sliceBytes, chunkCount,
      nNodes, ranksPerNode, chunkPosition);
  return cudaGetLastError() == cudaSuccess ? ncclSuccess
                                           : ncclUnhandledCudaError;
}

size_t layoutVectorBytes(const void* source, size_t sourcePitchBytes,
                         const void* destination,
                         size_t destinationPitchBytes, size_t sliceBytes);

template <bool Swizzle>
ncclResult_t dispatchPack(const void* source, size_t sourcePitchBytes,
                          void* destination, size_t sliceBytes,
                          size_t chunkCount, int nNodes, int ranksPerNode,
                          const int* chunkPosition, cudaStream_t stream) {
  switch (layoutVectorBytes(source, sourcePitchBytes, destination, sliceBytes,
                            sliceBytes)) {
    case 16:
      return launchPackTyped<uint4, Swizzle>(
          source, sourcePitchBytes, destination, sliceBytes, chunkCount,
          nNodes, ranksPerNode, chunkPosition, stream);
    case 8:
      return launchPackTyped<unsigned long long, Swizzle>(
          source, sourcePitchBytes, destination, sliceBytes, chunkCount,
          nNodes, ranksPerNode, chunkPosition, stream);
    case 4:
      return launchPackTyped<unsigned int, Swizzle>(
          source, sourcePitchBytes, destination, sliceBytes, chunkCount,
          nNodes, ranksPerNode, chunkPosition, stream);
    case 2:
      return launchPackTyped<unsigned short, Swizzle>(
          source, sourcePitchBytes, destination, sliceBytes, chunkCount,
          nNodes, ranksPerNode, chunkPosition, stream);
    default:
      return launchPackTyped<unsigned char, Swizzle>(
          source, sourcePitchBytes, destination, sliceBytes, chunkCount,
          nNodes, ranksPerNode, chunkPosition, stream);
  }
}

template <typename CopyType, bool HierarchicalAllGather>
ncclResult_t launchUnpackTyped(const void* source, void* destination,
                               size_t destinationPitchBytes,
                               size_t sliceBytes, size_t chunkCount,
                               int nNodes, int ranksPerNode,
                               const int* chunkOwner, cudaStream_t stream) {
  unpackSliceKernel<CopyType, HierarchicalAllGather>
      <<<layoutGrid<CopyType>(sliceBytes, chunkCount),
         kLayoutThreads, 0, stream>>>(
      static_cast<const unsigned char*>(source),
      static_cast<unsigned char*>(destination), destinationPitchBytes,
      sliceBytes, chunkCount, nNodes, ranksPerNode, chunkOwner);
  return cudaGetLastError() == cudaSuccess ? ncclSuccess
                                           : ncclUnhandledCudaError;
}

template <bool HierarchicalAllGather>
ncclResult_t dispatchUnpack(const void* source, void* destination,
                            size_t destinationPitchBytes,
                            size_t sliceBytes, size_t chunkCount,
                            int nNodes, int ranksPerNode,
                            const int* chunkOwner, cudaStream_t stream) {
  switch (layoutVectorBytes(source, sliceBytes, destination,
                            destinationPitchBytes, sliceBytes)) {
    case 16:
      return launchUnpackTyped<uint4, HierarchicalAllGather>(
          source, destination, destinationPitchBytes, sliceBytes,
          chunkCount, nNodes, ranksPerNode, chunkOwner, stream);
    case 8:
      return launchUnpackTyped<unsigned long long, HierarchicalAllGather>(
          source, destination, destinationPitchBytes, sliceBytes,
          chunkCount, nNodes, ranksPerNode, chunkOwner, stream);
    case 4:
      return launchUnpackTyped<unsigned int, HierarchicalAllGather>(
          source, destination, destinationPitchBytes, sliceBytes,
          chunkCount, nNodes, ranksPerNode, chunkOwner, stream);
    case 2:
      return launchUnpackTyped<unsigned short, HierarchicalAllGather>(
          source, destination, destinationPitchBytes, sliceBytes,
          chunkCount, nNodes, ranksPerNode, chunkOwner, stream);
    default:
      return launchUnpackTyped<unsigned char, HierarchicalAllGather>(
          source, destination, destinationPitchBytes, sliceBytes,
          chunkCount, nNodes, ranksPerNode, chunkOwner, stream);
  }
}

size_t layoutVectorBytes(const void* source, size_t sourcePitchBytes,
                         const void* destination,
                         size_t destinationPitchBytes, size_t sliceBytes) {
  const uintptr_t alignment = reinterpret_cast<uintptr_t>(source) |
      reinterpret_cast<uintptr_t>(destination) | sourcePitchBytes |
      destinationPitchBytes | sliceBytes;
  if ((alignment & 15) == 0) return 16;
  if ((alignment & 7) == 0) return 8;
  if ((alignment & 3) == 0) return 4;
  if ((alignment & 1) == 0) return 2;
  return 1;
}

template <typename CopyType>
ncclResult_t launchExpandTyped(const void* source, size_t sourcePitchBytes,
                               void* destination, size_t destinationPitchBytes,
                               size_t copyBytes, size_t frameCount,
                               cudaStream_t stream) {
  expandFramesKernel<CopyType>
      <<<layoutGrid<CopyType>(copyBytes, frameCount), kLayoutThreads, 0,
         stream>>>(
      static_cast<const unsigned char*>(source), sourcePitchBytes,
      static_cast<unsigned char*>(destination), destinationPitchBytes,
      copyBytes, frameCount);
  return cudaGetLastError() == cudaSuccess ? ncclSuccess
                                           : ncclUnhandledCudaError;
}

ncclResult_t dispatchExpand(const void* source, size_t sourcePitchBytes,
                            void* destination, size_t destinationPitchBytes,
                            size_t copyBytes, size_t frameCount,
                            cudaStream_t stream) {
  switch (layoutVectorBytes(source, sourcePitchBytes, destination,
                            destinationPitchBytes, copyBytes)) {
    case 16:
      return launchExpandTyped<uint4>(
          source, sourcePitchBytes, destination, destinationPitchBytes,
          copyBytes, frameCount, stream);
    case 8:
      return launchExpandTyped<unsigned long long>(
          source, sourcePitchBytes, destination, destinationPitchBytes,
          copyBytes, frameCount, stream);
    case 4:
      return launchExpandTyped<unsigned int>(
          source, sourcePitchBytes, destination, destinationPitchBytes,
          copyBytes, frameCount, stream);
    case 2:
      return launchExpandTyped<unsigned short>(
          source, sourcePitchBytes, destination, destinationPitchBytes,
          copyBytes, frameCount, stream);
    default:
      return launchExpandTyped<unsigned char>(
          source, sourcePitchBytes, destination, destinationPitchBytes,
          copyBytes, frameCount, stream);
  }
}

}  // namespace

ncclResult_t cocclLaunchPackSlice(const void* source,
                                  size_t sourcePitchBytes, void* destination,
                                  size_t sliceBytes, size_t chunkCount,
                                  cocclPipelineInputLayout inputLayout,
                                  int nNodes, int ranksPerNode,
                                  const int* chunkPosition,
                                  cudaStream_t stream) {
  if (source == nullptr || destination == nullptr || sliceBytes == 0 ||
      chunkCount == 0 || sourcePitchBytes < sliceBytes) {
    return ncclInvalidArgument;
  }
  const size_t vectorBytes = layoutVectorBytes(
      source, sourcePitchBytes, destination, sliceBytes, sliceBytes);
  if (inputLayout == cocclPipelineInputContiguous && vectorBytes < 16 &&
      (vectorBytes > 2 ||
       sliceBytes * chunkCount < kLayoutKernelCrossoverBytes)) {
    return cudaMemcpy2DAsync(
               destination, sliceBytes, source, sourcePitchBytes,
               sliceBytes, chunkCount, cudaMemcpyDeviceToDevice, stream) ==
            cudaSuccess
        ? ncclSuccess : ncclUnhandledCudaError;
  }
  return inputLayout == cocclPipelineInputHierarchicalSwizzle
      ? dispatchPack<true>(source, sourcePitchBytes, destination, sliceBytes,
                           chunkCount, nNodes, ranksPerNode, chunkPosition,
                           stream)
      : dispatchPack<false>(source, sourcePitchBytes, destination, sliceBytes,
                            chunkCount, nNodes, ranksPerNode, chunkPosition,
                            stream);
}

ncclResult_t cocclLaunchUnpackSlice(const void* source, void* destination,
                                    size_t destinationPitchBytes,
                                    size_t sliceBytes, size_t chunkCount,
                                    cocclPipelineOutputLayout outputLayout,
                                    int nNodes, int ranksPerNode,
                                    const int* chunkOwner,
                                    cudaStream_t stream) {
  if (source == nullptr || destination == nullptr || sliceBytes == 0 ||
      chunkCount == 0 || destinationPitchBytes < sliceBytes) {
    return ncclInvalidArgument;
  }
  const size_t vectorBytes = layoutVectorBytes(
      source, sliceBytes, destination, destinationPitchBytes, sliceBytes);
  if (outputLayout == cocclPipelineOutputContiguous && vectorBytes < 16 &&
      (vectorBytes > 2 ||
       sliceBytes * chunkCount < kLayoutKernelCrossoverBytes)) {
    return cudaMemcpy2DAsync(
               destination, destinationPitchBytes, source, sliceBytes,
               sliceBytes, chunkCount, cudaMemcpyDeviceToDevice, stream) ==
            cudaSuccess
        ? ncclSuccess : ncclUnhandledCudaError;
  }
  return outputLayout == cocclPipelineOutputHierarchicalAllGather
      ? dispatchUnpack<true>(
            source, destination, destinationPitchBytes, sliceBytes,
            chunkCount, nNodes, ranksPerNode, chunkOwner, stream)
      : dispatchUnpack<false>(
            source, destination, destinationPitchBytes, sliceBytes,
            chunkCount, nNodes, ranksPerNode, chunkOwner, stream);
}

ncclResult_t cocclLaunchExpandFrames(const void* source,
                                     size_t sourcePitchBytes,
                                     void* destination,
                                     size_t destinationPitchBytes,
                                     size_t copyBytes, size_t frameCount,
                                     cudaStream_t stream) {
  if (source == nullptr || destination == nullptr || copyBytes == 0 ||
      frameCount == 0 || sourcePitchBytes < copyBytes ||
      destinationPitchBytes < copyBytes) {
    return ncclInvalidArgument;
  }
  if (frameCount - 1 > SIZE_MAX / sourcePitchBytes ||
      frameCount - 1 > SIZE_MAX / destinationPitchBytes) {
    return ncclInvalidArgument;
  }
  return dispatchExpand(source, sourcePitchBytes, destination,
                        destinationPitchBytes, copyBytes, frameCount, stream);
}

namespace {

__global__ void safeCopyKernel(const unsigned char* source,
                               unsigned char* destination, size_t bytes) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < bytes) destination[index] = source[index];
}

// Control transfers only: frame metadata and pipeline plans are small, but
// the per-slot scratch grows lazily if a caller needs more. Older allocations
// are retired (not freed) because a queued async transfer may still read the
// old pointer on the same stream.
constexpr size_t kSafeCopyScratchBytes = 4096;
constexpr int kSafeCopyHostBounces = 4;

struct SafeCopyBounce {
  unsigned char* host = nullptr;
  size_t capacity = 0;
  cudaEvent_t done = nullptr;
  bool pending = false;
};

struct SafeCopySlotState {
  std::mutex mutex;
  unsigned char* deviceScratch = nullptr;
  size_t capacity = 0;
  SafeCopyBounce bounces[kSafeCopyHostBounces];
  unsigned nextBounce = 0;
  std::vector<void*> retired;
};

struct SafeCopyStreamState {
  std::unique_ptr<SafeCopySlotState[]> slots;
  SafeCopyStreamState() : slots(new SafeCopySlotState[kCocclSafeCopyMaxSlots]) {}
};

std::mutex safeCopyMapMutex;
// Each (device, stream) owns independent scratch arrays for every ring slot.
// Slot k and slot k+1 never share a device bounce or pinned host bounce.
std::map<std::pair<int, void*>, std::unique_ptr<SafeCopyStreamState>>
    safeCopyStreams;

SafeCopySlotState* slotStateFor(cudaStream_t stream, int slot) {
  if (slot < 0 || slot >= kCocclSafeCopyMaxSlots) return nullptr;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(safeCopyMapMutex);
  auto key = std::make_pair(device, (void*)stream);
  auto it = safeCopyStreams.find(key);
  if (it == safeCopyStreams.end()) {
    std::unique_ptr<SafeCopyStreamState> state(new SafeCopyStreamState());
    auto inserted = safeCopyStreams.emplace(key, std::move(state));
    it = inserted.first;
  }
  return &it->second->slots[slot];
}

ncclResult_t ensureScratchCapacity(SafeCopySlotState& state, size_t bytes) {
  if (state.capacity >= bytes) return ncclSuccess;
  size_t capacity = kSafeCopyScratchBytes;
  if (bytes > capacity) capacity = bytes;
  void* device = nullptr;
  if (cudaMalloc(&device, capacity) != cudaSuccess) {
    cudaGetLastError();
    return ncclUnhandledCudaError;
  }
  unsigned char* hosts[kSafeCopyHostBounces] = {};
  for (int i = 0; i < kSafeCopyHostBounces; ++i) {
    void* host = nullptr;
    if (cudaHostAlloc(&host, capacity, cudaHostAllocPortable) !=
        cudaSuccess) {
      cudaGetLastError();
      for (int j = 0; j < i; ++j) (void)cudaFreeHost(hosts[j]);
      (void)cudaFree(device);
      return ncclUnhandledCudaError;
    }
    hosts[i] = static_cast<unsigned char*>(host);
  }
  if (state.deviceScratch != nullptr) state.retired.push_back(state.deviceScratch);
  for (int i = 0; i < kSafeCopyHostBounces; ++i) {
    if (state.bounces[i].host != nullptr) {
      state.retired.push_back(state.bounces[i].host);
    }
    state.bounces[i].host = hosts[i];
    state.bounces[i].capacity = capacity;
  }
  state.deviceScratch = static_cast<unsigned char*>(device);
  state.capacity = capacity;
  return ncclSuccess;
}

ncclResult_t acquireBounce(SafeCopySlotState& state, SafeCopyBounce** out) {
  SafeCopyBounce& bounce =
      state.bounces[state.nextBounce++ % kSafeCopyHostBounces];
  if (bounce.done == nullptr) {
    if (cudaEventCreateWithFlags(&bounce.done, cudaEventDisableTiming) !=
        cudaSuccess) {
      cudaGetLastError();
      return ncclUnhandledCudaError;
    }
  } else if (bounce.pending) {
    if (cudaEventSynchronize(bounce.done) != cudaSuccess) {
      cudaGetLastError();
      return ncclUnhandledCudaError;
    }
    bounce.pending = false;
  }
  *out = &bounce;
  return ncclSuccess;
}

bool isPinnedHostMemory(const void* host) {
  cudaPointerAttributes attributes = {};
  if (cudaPointerGetAttributes(&attributes, host) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attributes.type == cudaMemoryTypeHost;
}

ncclResult_t launchSafeCopyKernel(const void* source, void* destination,
                                  size_t bytes, cudaStream_t stream) {
  const unsigned int blocks = (unsigned int)((bytes + 255) / 256);
  safeCopyKernel<<<blocks, 256, 0, stream>>>(
      static_cast<const unsigned char*>(source),
      static_cast<unsigned char*>(destination), bytes);
  return cudaGetLastError() == cudaSuccess ? ncclSuccess
                                           : ncclUnhandledCudaError;
}

}  // namespace

ncclResult_t cocclCopyDeviceToHostSafeSlot(void* host, const void* device,
                                           size_t bytes, cudaStream_t stream,
                                           int slot) {
  if (host == nullptr || device == nullptr) return ncclInvalidArgument;
  if (bytes == 0) return ncclSuccess;
  SafeCopySlotState* state = slotStateFor(stream, slot);
  if (state == nullptr) return ncclInvalidArgument;
  std::lock_guard<std::mutex> lock(state->mutex);
  NCCLCHECK(ensureScratchCapacity(*state, bytes));
  NCCLCHECK(launchSafeCopyKernel(device, state->deviceScratch, bytes,
                                 stream));
  if (isPinnedHostMemory(host)) {
    // Pinned destination: the async D2H is genuinely non-blocking.
    if (cudaMemcpyAsync(host, state->deviceScratch, bytes,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
      return ncclUnhandledCudaError;
    }
    return ncclSuccess;
  }
  // Pageable destination: bounce through this slot's pinned host buffer so
  // cudaMemcpyAsync never falls back to a synchronous pageable copy.
  SafeCopyBounce* bounce = nullptr;
  NCCLCHECK(acquireBounce(*state, &bounce));
  if (cudaMemcpyAsync(bounce->host, state->deviceScratch, bytes,
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
    return ncclUnhandledCudaError;
  }
  if (cudaEventRecord(bounce->done, stream) != cudaSuccess) {
    return ncclUnhandledCudaError;
  }
  bounce->pending = true;
  if (cudaEventSynchronize(bounce->done) != cudaSuccess) {
    return ncclUnhandledCudaError;
  }
  bounce->pending = false;
  std::memcpy(host, bounce->host, bytes);
  return ncclSuccess;
}

ncclResult_t cocclCopyHostToDeviceSafeSlot(void* device, const void* host,
                                           size_t bytes, cudaStream_t stream,
                                           int slot) {
  if (device == nullptr || host == nullptr) return ncclInvalidArgument;
  if (bytes == 0) return ncclSuccess;
  SafeCopySlotState* state = slotStateFor(stream, slot);
  if (state == nullptr) return ncclInvalidArgument;
  std::lock_guard<std::mutex> lock(state->mutex);
  NCCLCHECK(ensureScratchCapacity(*state, bytes));
  if (isPinnedHostMemory(host)) {
    if (cudaMemcpyAsync(state->deviceScratch, host, bytes,
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      return ncclUnhandledCudaError;
    }
    return launchSafeCopyKernel(state->deviceScratch, device, bytes, stream);
  }
  // Pageable source: CPU-copy into this slot's pinned bounce, then DMA.
  SafeCopyBounce* bounce = nullptr;
  NCCLCHECK(acquireBounce(*state, &bounce));
  std::memcpy(bounce->host, host, bytes);
  if (cudaMemcpyAsync(state->deviceScratch, bounce->host, bytes,
                      cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    return ncclUnhandledCudaError;
  }
  if (cudaEventRecord(bounce->done, stream) != cudaSuccess) {
    return ncclUnhandledCudaError;
  }
  bounce->pending = true;
  return launchSafeCopyKernel(state->deviceScratch, device, bytes, stream);
}

ncclResult_t cocclCopyDeviceToHostSafe(void* host, const void* device,
                                       size_t bytes, cudaStream_t stream) {
  return cocclCopyDeviceToHostSafeSlot(host, device, bytes, stream, 0);
}

ncclResult_t cocclCopyHostToDeviceSafe(void* device, const void* host,
                                       size_t bytes, cudaStream_t stream) {
  return cocclCopyHostToDeviceSafeSlot(device, host, bytes, stream, 0);
}
