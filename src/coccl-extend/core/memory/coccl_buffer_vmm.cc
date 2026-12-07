#include "core/memory/coccl_buffer_internal.h"

#if COCCL_HAVE_VMM

#include "checks.h"
#include "core/config/coccl_config.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <iterator>
#include <stdint.h>

// HIP VMM port. The original CUDA implementation went through RCCL's
// CUPFN(cuMem*) indirection, which does not exist on ROCm. HIP exposes the
// same VMM operations directly, with `void*` addresses instead of CUdeviceptr;
// all address arithmetic therefore goes through char* pointers.
//
// Since M6 (2026-11-30) the pool is lazy: createBlock() only reserves VA, a
// slice's physical backing is created on first use in ensureMapped(), and
// vmmMaintain() releases fully free mappings back to the driver. VA stays
// reserved (pointers must be stable); only physical memory is returned.
#define HIPVMMCHECK(cmd)                                                     \
  do {                                                                       \
    hipError_t err_ = (cmd);                                                 \
    if (err_ != hipSuccess) {                                                \
      WARN("HIP VMM failure %d '%s' at %s:%d", (int)err_,                    \
           hipGetErrorString(err_), __FILE__, __LINE__);                     \
      return ncclUnhandledCudaError;                                         \
    }                                                                        \
  } while (false)

#define HIPVMMCHECKGOTO(cmd, res, label)                                     \
  do {                                                                       \
    hipError_t err_ = (cmd);                                                 \
    if (err_ != hipSuccess) {                                                \
      WARN("HIP VMM failure %d '%s' at %s:%d", (int)err_,                    \
           hipGetErrorString(err_), __FILE__, __LINE__);                     \
      res = ncclUnhandledCudaError;                                          \
      goto label;                                                            \
    }                                                                        \
  } while (false)

#define HIPVMMCHECKIGNORE(cmd)                                               \
  do {                                                                       \
    hipError_t err_ = (cmd);                                                 \
    if (err_ != hipSuccess) {                                                \
      INFO(NCCL_ALL, "%s:%d HIP VMM failure %d '%s'", __FILE__, __LINE__,    \
           (int)err_, hipGetErrorString(err_));                              \
    }                                                                        \
  } while (false)

namespace coccl_buffer {
namespace {

size_t alignUpTo(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

void buildAllocationProp(VmmPool* pool, hipMemAllocationProp* prop) {
  *prop = {};
  prop->type = hipMemAllocationTypePinned;
  // V0 showed the dmabuf path is unusable here (EINVAL for reg_dmabuf_mr and
  // a segfault at NCCL_DMABUF_ENABLE=1), so no exportable handle type.
  prop->requestedHandleTypes = hipMemHandleTypeNone;
  prop->location.type = hipMemLocationTypeDevice;
  prop->location.id = pool->cuDev;
  if (pool->gpuDirectRdma) prop->allocFlags.gpuDirectRDMACapable = 1;
}

bool reusable(VmmSlice* slice) {
  if (slice->state == SliceState::Free) return true;
  if (slice->state != SliceState::Pending) return false;

  const cudaError_t status = cudaEventQuery(slice->doneEvent);
  if (status == cudaSuccess) {
    slice->state = SliceState::Free;
    slice->pendingStream = nullptr;
    return true;
  }
  return false;
}

bool reusableOnStream(VmmSlice* slice, cudaStream_t stream,
                      bool allowPendingReuse) {
  return allowPendingReuse && slice->state == SliceState::Pending &&
          slice->pendingStream == stream
      ? true
      : reusable(slice);
}

void mergeFreeSlices(VmmBlock* block) {
  for (auto current = block->slices.begin(); current != block->slices.end();) {
    auto next = std::next(current);
    if (next == block->slices.end()) break;
    if (reusable(&*current) && reusable(&*next) &&
        current->offset + current->bytes == next->offset) {
      current->bytes += next->bytes;
      if (next->doneEvent != nullptr) {
        HIPVMMCHECKIGNORE(cudaEventDestroy(next->doneEvent));
      }
      block->slices.erase(next);
    } else {
      ++current;
    }
  }
}

bool canGrow(VmmBlock* block) {
  for (VmmSlice& slice : block->slices) {
    if (slice.state == SliceState::InUse) return false;
  }
  return true;
}

ncclResult_t waitForBlock(VmmBlock* block) {
  for (VmmSlice& slice : block->slices) {
    if (slice.state == SliceState::Pending) {
      HIPVMMCHECK(cudaEventSynchronize(slice.doneEvent));
      slice.state = SliceState::Free;
      slice.pendingStream = nullptr;
    }
  }
  return ncclSuccess;
}

ncclResult_t setPeerAccess(VmmPool* pool, void* ptr, size_t bytes) {
  int deviceCount = 0;
  HIPVMMCHECK(cudaGetDeviceCount(&deviceCount));
  for (int dev = 0; dev < deviceCount; ++dev) {
    int canAccess = dev == pool->cudaDev;
    if (!canAccess) {
      HIPVMMCHECK(cudaDeviceCanAccessPeer(&canAccess, dev, pool->cudaDev));
    }
    if (!canAccess) continue;

    hipMemAccessDesc access = {};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = dev;
    access.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t err = hipMemSetAccess(ptr, bytes, &access, 1);
    if (err != hipSuccess) {
      WARN("HIP VMM setAccess failure %d '%s' ptr %p bytes %zu dev %d",
           (int)err, hipGetErrorString(err), ptr, bytes, dev);
      return ncclUnhandledCudaError;
    }
  }
  return ncclSuccess;
}

// Map one gran-aligned batch: create a physical handle and map it into the
// block's VA at `offset`. The mapping is appended in ascending offset order.
ncclResult_t mapBatch(VmmPool* pool, VmmBlock* block, size_t offset,
                      size_t bytes) {
  hipMemAllocationProp prop = {};
  buildAllocationProp(pool, &prop);

  hipMemGenericAllocationHandle_t handle = 0;
  HIPVMMCHECK(hipMemCreate(&handle, bytes, &prop, 0));
  const hipError_t mapped =
      hipMemMap(static_cast<char*>(block->ptr) + offset, bytes, 0, handle, 0);
  if (mapped != hipSuccess) {
    WARN("HIP VMM map failure %d '%s' at %s:%d (offset %zu bytes %zu)",
         (int)mapped, hipGetErrorString(mapped), __FILE__, __LINE__, offset,
         bytes);
    HIPVMMCHECKIGNORE(hipMemRelease(handle));
    return ncclUnhandledCudaError;
  }

  VmmMapping mapping;
  mapping.offset = offset;
  mapping.bytes = bytes;
  mapping.handle = handle;
  auto position = std::upper_bound(
      block->mappings.begin(), block->mappings.end(), offset,
      [](size_t value, const VmmMapping& existing) {
        return value < existing.offset;
      });
  block->mappings.insert(position, mapping);
  block->mappedBytes += bytes;
  pool->mappedBytes += bytes;
  return ncclSuccess;
}

// Give the block's address range [0, end) physical backing, end <= capacity.
// Mappings always form a contiguous prefix starting at block->ptr and are
// created as ONE handle for the whole range. Callers pass the full capacity.
//
// Why not mapChunkBytes batches: with several handles per block the DTK 26.04
// driver loses copy-engine coherency after a reclaim cycle (unmap + remap).
// GPU kernels keep working, but hipMemcpy through the SDMA engine then reads
// the previous physical pages, so every host-side frame-metadata read and the
// raw decompress copy silently see stale data. /tmp/vmm-repro4.cc reproduces
// it in four processes with peer access (3 of 8 rounds lost with 64 MiB
// batches, 0 of 8 with one handle per block); COCCL sees it as
// "a2a frame metadata invalid" -> ncclInvalidUsage in AllReduce/ReduceScatter
// whenever reclaim unmaps the workspace.
//
// Why not just the requested slice: this Hygon HIP driver rejects
// hipMemSetAccess() on a range that fills a hole between mappings created
// earlier (EINVAL 'invalid argument'; see /tmp/m6-vmmtest), and VMM memory
// faults on first touch without a successful setAccess. Partial prefix
// mappings also fault after growBlock() recycles the VA (memseq, 16 MiB
// stage), so a block is mapped all-or-nothing from its base; reclaim releases
// whole blocks, keeping the invariant "unmapped, or mapped [0, capacity)".
ncclResult_t ensureMapped(VmmBlock* block, size_t end) {
  VmmPool* pool = block->pool;
  // Slices are 256-byte aligned; physical mappings must be multiples of the
  // VMM granularity (4 KiB here).
  end = std::min(alignUpTo(end, pool->granularity), block->capacity);
  size_t cursor = 0;
  for (const VmmMapping& mapping : block->mappings) {
    cursor = std::max(cursor, mapping.offset + mapping.bytes);
  }
  if (end <= cursor) return ncclSuccess;
  if (cursor < end) {
    NCCLCHECK(mapBatch(pool, block, cursor, end - cursor));
    cursor = end;
  }
  block->everMapped = true;
  // Access permissions are per mapped page; grant them for the whole mapping
  // (cheap, 0.03-0.48 ms/GiB).
  return setPeerAccess(pool, block->ptr, end);
}

ncclResult_t deregisterAll(VmmBlock* block) {
  for (BufferRegistration& registration : block->registrations) {
    // handle == nullptr means the communicator was only tracked, see
    // ensureRegistration().
    if (registration.handle == nullptr) continue;
    NCCLCHECK(deregisterBuffer(&registration));
    block->pool->registeredBytes -= registration.bytes;
  }
  block->registrations.clear();
  return ncclSuccess;
}

ncclResult_t ensureRegistration(VmmBlock* block, ncclComm_t comm,
                                cocclBufferRegistrationKind requested) {
  if (comm == nullptr) return ncclSuccess;
  for (BufferRegistration& registration : block->registrations) {
    if (registration.comm == comm) {
      registration.kind = requested;
      return ncclSuccess;
    }
  }

  // HIP VMM memory must not be handed to ncclCommRegister on this platform.
  // Registration succeeds, but the network transport then silently delivers
  // nothing for transfers out of (or into) the VMM range: on 2n8r the peer
  // receives zeros, and COCCL's A2A/ReduceScatter results come back wrong.
  // The same test with ncclMemAlloc memory registered on both sides passes,
  // and unregistered VMM memory also passes, so this is specific to
  // registered VMM mappings (they are created with hipMemHandleTypeNone and
  // cannot be exported to the NIC). Track the communicator for pool
  // bookkeeping/reuse decisions, but leave the transfer path to RCCL's own
  // per-transfer staging. See V3-RESULTS.md, "VMM + ncclCommRegister".
  BufferRegistration registration;
  registration.comm = comm;
  registration.ptr = block->ptr;
  registration.bytes = block->capacity;
  registration.kind = requested;
  block->registrations.push_back(registration);
  INFO(COCCL_MEMORY,
       "COCCL VMM buffer comm %p tracked (not ncclCommRegister'd: "
       "registered VMM memory breaks cross-node transfers) bytes %zu",
       comm, block->capacity);
  return ncclSuccess;
}

void resetSlices(VmmBlock* block) {
  for (VmmSlice& slice : block->slices) {
    if (slice.doneEvent != nullptr) {
      HIPVMMCHECKIGNORE(cudaEventDestroy(slice.doneEvent));
    }
  }
  block->slices.clear();
  VmmSlice slice;
  slice.bytes = block->capacity;
  slice.block = block;
  block->slices.push_back(slice);
}

// Reserve VA only; physical backing is created on first use by ensureMapped().
ncclResult_t createBlock(VmmPool* pool, size_t requested,
                         VmmBlock** result) {
  ncclResult_t ret = ncclSuccess;
  const size_t capacity = alignUpTo(requested, pool->chunkBytes);
  void* reservation = nullptr;
  std::unique_ptr<VmmBlock> block(new VmmBlock());
  block->pool = pool;
  block->cudaDev = pool->cudaDev;
  block->capacity = capacity;

  // P2a workaround (2026-12-06): in window mode a block is a range carved from
  // the shared VA window (see coccl_buffer_window.cc). If the window cannot
  // fit this request, fall through to the original reservation path;
  // vmmWindowCarve() has already warned once per window.
  if (pool->window != nullptr) {
    size_t windowOffset = 0;
    if (vmmWindowCarve(pool->window, capacity, &windowOffset)) {
      block->window = pool->window;
      block->windowBacked = true;
      block->windowOffset = windowOffset;
      block->ptr =
          static_cast<char*>(vmmWindowBase(pool->window)) + windowOffset;
      resetSlices(block.get());
      pool->virtualBytes += capacity;
      *result = block.get();
      pool->blocks.push_back(std::move(block));
      return ncclSuccess;
    }
  }

  HIPVMMCHECKGOTO(hipMemAddressReserve(&reservation, capacity,
                                       pool->granularity, nullptr, 0),
                  ret, fail);
  block->ptr = reservation;

  resetSlices(block.get());
  pool->virtualBytes += capacity;
  *result = block.get();
  pool->blocks.push_back(std::move(block));
  INFO(COCCL_MEMORY,
       "COCCL VMM reservation comm %p requested %zu reserved %zu virtual %zu "
       "mapped %zu registered %zu",
       pool->ownerComm, requested, capacity, pool->virtualBytes,
       pool->mappedBytes, pool->registeredBytes);
  return ncclSuccess;

fail:
  WARN("COCCL VMM block reservation failed: requested %zu capacity %zu "
       "chunk %zu (virtual %zu mapped %zu)", requested, capacity,
       pool->chunkBytes, pool->virtualBytes, pool->mappedBytes);
  if (reservation != nullptr) {
    HIPVMMCHECKIGNORE(hipMemAddressFree(reservation, capacity));
  }
  return ret;
}

// Grow a block. The old physical memory is released rather than migrated to
// the new VA: moving a handle to a second reservation leaves the DTK 26.04
// driver's copy engine with a stale translation, and every later unmap/remap
// cycle then silently serves host reads from the old pages (/tmp/vmm-repro*.cc).
// growBlock only runs on an idle block (canGrow + waitForBlock), so the
// released contents were scratch and the next ensureMapped() maps it again.
ncclResult_t growBlock(VmmBlock* block, size_t requested) {
  VmmPool* pool = block->pool;
  const size_t oldCapacity = block->capacity;
  const size_t newCapacity = alignUpTo(requested, pool->chunkBytes);
  void* newReservation = nullptr;

  HIPVMMCHECK(cudaSetDevice(block->cudaDev));
  NCCLCHECK(waitForBlock(block));

  // Reserve the larger range before releasing the old one. The old VA must
  // never be recycled into the new reservation: the DTK 26.04 stack keeps
  // stale translations for a remapped address (CE) and NCCL's IPC cache is
  // keyed by VA, so a block that grows back into its previous address serves
  // stale metadata (/tmp/va-walk-probe.hip free-first variant: a2a frame
  // metadata invalid at 8 MiB). The cost is that ascending-size walks can
  // run out of a contiguous VA hole while the old range is still held; that
  // failure is an honest OOM, not corruption.
  HIPVMMCHECK(hipMemAddressReserve(&newReservation, newCapacity,
                                   pool->granularity, nullptr, 0));

  NCCLCHECK(deregisterAll(block));
  for (const VmmMapping& mapping : block->mappings) {
    HIPVMMCHECK(hipMemUnmap(static_cast<char*>(block->ptr) + mapping.offset,
                            mapping.bytes));
    HIPVMMCHECK(hipMemRelease(mapping.handle));
    pool->mappedBytes -= mapping.bytes;
  }
  block->mappings.clear();
  block->mappedBytes = 0;
  HIPVMMCHECK(hipMemAddressFree(block->ptr, oldCapacity));

  block->ptr = newReservation;
  block->capacity = newCapacity;
  pool->virtualBytes += newCapacity - oldCapacity;
  // growBlock only runs with no InUse slices (canGrow) and after
  // waitForBlock(); the block is idle, so its slice table restarts as one
  // free slice covering the enlarged capacity.
  resetSlices(block);
  INFO(COCCL_MEMORY,
       "COCCL VMM growth comm %p requested %zu reserved %zu ptr %p virtual "
       "%zu mapped %zu registered %zu",
       pool->ownerComm, requested, newCapacity, block->ptr,
       pool->virtualBytes, pool->mappedBytes, pool->registeredBytes);
  return ncclSuccess;
}

ncclResult_t acquireFromBlock(VmmBlock* block, size_t bytes,
                              ncclComm_t registeredComm,
                              cocclBufferRegistrationKind registration,
                              cudaStream_t stream,
                              cocclBufferHandle* buffer) {
  mergeFreeSlices(block);
  const bool registered = registeredComm == nullptr ||
      std::any_of(block->registrations.begin(), block->registrations.end(),
                  [registeredComm](const BufferRegistration& existing) {
                    return existing.comm == registeredComm;
                  });
  for (auto slice = block->slices.begin(); slice != block->slices.end();
       ++slice) {
    if (!reusableOnStream(&*slice, stream, registered) ||
        slice->bytes < bytes) {
      continue;
    }

    // First use of a reclaimed block pays the physical mapping here. The whole
    // block is mapped, not just the slice: partial (prefix) mappings are unsafe
    // on this driver once the VA is recycled by growBlock() -- memseq at 16 MiB
    // faulted inside a freshly mapped, access-granted 64 MiB block whose VA had
    // earlier held partially mapped blocks (see /tmp/m6-vmmtest). Reclaim is
    // therefore block-granular too.
    {
      ncclResult_t ret = ncclSuccess;
      if (block->windowBacked) {
        // Window blocks share one monotonically mapped prefix: this only
        // appends a mapping when the request extends past it (never unmaps).
        hipMemAllocationProp prop = {};
        buildAllocationProp(block->pool, &prop);
        size_t newlyMapped = 0;
        ret = vmmWindowEnsureMapped(block->window, block->cudaDev,
                                    block->windowOffset, block->capacity, prop,
                                    block->pool->granularity, &newlyMapped);
        block->pool->mappedBytes += newlyMapped;
      } else {
        ret = ensureMapped(block, block->capacity);
      }
      if (ret != ncclSuccess) return ret;
    }

    const bool pendingReuse = slice->state == SliceState::Pending;
    if (slice->bytes > bytes && !pendingReuse) {
      VmmSlice remainder;
      remainder.offset = slice->offset + bytes;
      remainder.bytes = slice->bytes - bytes;
      remainder.block = block;
      slice->bytes = bytes;
      block->slices.insert(std::next(slice), remainder);
    }

    slice->state = SliceState::InUse;
    slice->pendingStream = nullptr;
    buffer->ptr = static_cast<char*>(block->ptr) + slice->offset;
    buffer->bytes = slice->bytes;
    buffer->ownerComm = block->pool->ownerComm;
    buffer->block = block;
    buffer->slice = &*slice;
    ncclResult_t ret =
        ensureRegistration(block, registeredComm, registration);
    if (ret == ncclSuccess) return ncclSuccess;
    slice->state = SliceState::Free;
    *buffer = {};
    return ret;
  }
  return ncclInProgress;
}

ncclResult_t releaseBlock(VmmBlock* block) {
  VmmPool* pool = block->pool;
  NCCLCHECK(deregisterAll(block));
  for (VmmSlice& slice : block->slices) {
    if (slice.doneEvent != nullptr) {
      HIPVMMCHECK(cudaEventDestroy(slice.doneEvent));
    }
  }
  if (block->windowBacked) {
    // Window mappings are never released (no unmap/remap on this driver); the
    // VA range goes back to the shared free list for reuse by any pool on the
    // device.
    vmmWindowReturn(block->window, block->windowOffset, block->capacity);
    pool->virtualBytes -= block->capacity;
    return ncclSuccess;
  }
  for (const VmmMapping& mapping : block->mappings) {
    HIPVMMCHECK(hipMemUnmap(static_cast<char*>(block->ptr) + mapping.offset,
                            mapping.bytes));
    HIPVMMCHECK(hipMemRelease(mapping.handle));
    pool->mappedBytes -= mapping.bytes;
  }
  block->mappings.clear();
  block->mappedBytes = 0;
  HIPVMMCHECK(hipMemAddressFree(block->ptr, block->capacity));
  pool->virtualBytes -= block->capacity;
  return ncclSuccess;
}

bool blockFullyFree(VmmBlock* block) {
  for (const VmmSlice& slice : block->slices) {
    if (slice.state != SliceState::Free) return false;
  }
  return true;
}

// Return a block's physical memory to the driver. The VA reservation and the
// (now Free) slices stay; the next acquire on this block maps it again.
ncclResult_t unmapBlock(VmmBlock* block) {
  VmmPool* pool = block->pool;
  for (const VmmMapping& mapping : block->mappings) {
    HIPVMMCHECK(hipMemUnmap(static_cast<char*>(block->ptr) + mapping.offset,
                            mapping.bytes));
    HIPVMMCHECK(hipMemRelease(mapping.handle));
    pool->mappedBytes -= mapping.bytes;
  }
  block->mappings.clear();
  block->mappedBytes = 0;
  return ncclSuccess;
}

}  // namespace

ncclResult_t vmmInit(VmmPool* pool, ncclComm_t ownerComm, bool eager,
                     bool* available) {
  *available = false;
  pool->ownerComm = ownerComm;
  pool->cudaDev = ownerComm->cudaDev;
  pool->gpuDirectRdma = false;

  // V0: no ncclCuMemEnable() and no GPU_DIRECT_RDMA attributes here. The ROCm
  // build returns 0 / invalid-argument for those, while VMM allocation,
  // peer access and ncclCommRegister all work.
  HIPVMMCHECK(cudaSetDevice(pool->cudaDev));
  pool->cuDev = pool->cudaDev;

  hipMemAllocationProp prop = {};
  buildAllocationProp(pool, &prop);
  size_t granularity = 0;
  if (hipMemGetAllocationGranularity(
          &granularity, &prop,
          hipMemAllocationGranularityRecommended) != hipSuccess) {
    INFO(COCCL_MEMORY,
         "COCCL VMM unavailable on comm %p dev %d: granularity query failed",
         ownerComm, pool->cudaDev);
    return ncclSuccess;
  }
  if (granularity == 0) granularity = 4096;
  pool->granularity = granularity;

  cocclBufferConfig config;
  if (cocclConfigInitialize()) config = cocclGetConfig().buffer;
  pool->chunkBytes = alignUpTo(std::max(config.physicalChunkBytes, granularity),
                               granularity);
  pool->mapChunkBytes = alignUpTo(std::max(config.mapChunkBytes, granularity),
                                  granularity);
  // Eager mode: never unmap. `mappedBytes <= SIZE_MAX` is always true, so
  // vmmMaintain promotes completed slices but never releases a mapping, which
  // is the 2.22.3 behaviour (and removes the map/unmap churn the reclaim
  // watermarks introduce when the working set oscillates).
  pool->retentionHighBytes =
      eager ? SIZE_MAX : config.retentionHighBytes;
  pool->retentionTargetBytes = config.retentionTargetBytes;
  // P2a workaround (2026-12-06): carve blocks from one process-level VA window
  // instead of reserving a new range per size. `window_bytes = 0` keeps the
  // original per-block reservation path; 1536 MiB covers the largest single
  // request measured on this cluster (2n8r AllGather 128 MiB/rank: 1376 MiB)
  // while leaving margin under DTK's ~2 GiB per-process VA cap. The window is
  // shared by every pool on this device and lives for the process (see
  // coccl_buffer_window.cc).
  pool->window = nullptr;
  if (config.windowBytes != 0) {
    pool->window =
        vmmWindowAcquire(pool->cudaDev, config.windowBytes, pool->granularity,
                         pool->chunkBytes, ownerComm);
  }
  *available = true;
  INFO(COCCL_MEMORY,
       "COCCL VMM available comm %p dev %d%s granularity %zu chunk %zu "
       "map_chunk %zu retention_high %zu retention_target %zu",
       ownerComm, pool->cudaDev, eager ? " (eager, no reclaim)" : "",
       pool->granularity, pool->chunkBytes,
       pool->mapChunkBytes, pool->retentionHighBytes,
       pool->retentionTargetBytes);
  return ncclSuccess;
}

ncclResult_t vmmMaintain(VmmPool* pool) {
  if (pool->blocks.empty()) return ncclSuccess;
  HIPVMMCHECK(cudaSetDevice(pool->cudaDev));

  // 1. Completion-aware promotion: slices whose stream event has fired are
  //    free again, and adjacent free slices are merged.
  for (auto& blockPtr : pool->blocks) {
    VmmBlock* block = blockPtr.get();
    for (VmmSlice& slice : block->slices) {
      if (slice.state == SliceState::Pending &&
          cudaEventQuery(slice.doneEvent) == cudaSuccess) {
        slice.state = SliceState::Free;
        slice.pendingStream = nullptr;
      }
    }
    mergeFreeSlices(block);
  }

  // P2a workaround: window mappings are never released (an unmap/remap would
  // re-enter the DTK 26.04 copy-engine hazard this window exists to avoid), so
  // reclaim is a no-op when the pool owns a window.
  if (pool->window != nullptr) return ncclSuccess;

  if (pool->mappedBytes <= pool->retentionHighBytes) return ncclSuccess;

  // 2. Release whole blocks that have no live slices, oldest/lowest first,
  //    until the target watermark is reached. Reclaim granularity is one block:
  //    a block with an in-use slice keeps its mapped prefix, and the next
  //    acquire extends/rebuilds it from the base (see ensureMapped).
  size_t released = 0;
  for (auto& blockPtr : pool->blocks) {
    if (pool->mappedBytes <= pool->retentionTargetBytes) break;
    VmmBlock* block = blockPtr.get();
    if (block->mappedBytes == 0 || !blockFullyFree(block)) continue;
    released += block->mappedBytes;
    NCCLCHECK(unmapBlock(block));
  }

  if (released != 0) {
    INFO(COCCL_MEMORY,
         "COCCL VMM reclaim comm %p released %zu mapped %zu virtual %zu "
         "registered %zu retention_high %zu retention_target %zu",
         pool->ownerComm, released, pool->mappedBytes, pool->virtualBytes,
         pool->registeredBytes, pool->retentionHighBytes,
         pool->retentionTargetBytes);
  }
  return ncclSuccess;
}

ncclResult_t vmmAcquire(VmmPool* pool, ncclComm_t registeredComm,
                        cocclBufferRegistrationKind registration,
                        size_t bytes, cudaStream_t stream,
                        cocclBufferHandle* buffer) {
  NCCLCHECK(vmmMaintain(pool));

  for (auto& block : pool->blocks) {
    ncclResult_t ret = acquireFromBlock(block.get(), bytes, registeredComm,
                                        registration, stream, buffer);
    if (ret == ncclSuccess) return ncclSuccess;
    if (ret != ncclInProgress) return ret;
  }

  // Grow only blocks whose VA has never been mapped (everMapped == false).
  // Re-growing a used block unmaps and re-reserves its VA; the DTK 26.04 stack
  // then keeps stale translations for that address, and copy-engine traffic
  // through it silently reads/writes the previous physical pages. In the framed
  // AllReduce path this shows up as cross-peer frame duplication once a block
  // has been grown twice (1n4r walk 1->8->32 MiB: 3/4 of the output quarters
  // off by one peer). Growing a never-mapped block is safe because its VA has
  // not been exposed to the GPU or to peer mappings yet.
  //
  // Window mode never grows a block: growBlock() would unmap and free VA that
  // belongs to the shared window reservation. A larger request instead gets a
  // fresh range from the window (createBlock below).
  VmmBlock* grow = nullptr;
  if (pool->window == nullptr) {
    for (auto& block : pool->blocks) {
      if (block->capacity < bytes && !block->everMapped &&
          canGrow(block.get()) &&
          (grow == nullptr || block->capacity > grow->capacity)) {
        grow = block.get();
      }
    }
  }
  if (grow != nullptr) {
    NCCLCHECK(growBlock(grow, bytes));
    return acquireFromBlock(grow, bytes, registeredComm, registration, stream,
                            buffer);
  }

  // P2a workaround: return fully free window blocks to the shared arena so a
  // larger request can reuse their (already mapped) VA instead of extending
  // the window. This is bookkeeping only -- no unmap, no remap.
  if (pool->window != nullptr) {
    for (auto block = pool->blocks.begin(); block != pool->blocks.end();) {
      if ((*block)->windowBacked && blockFullyFree(block->get())) {
        NCCLCHECK(releaseBlock(block->get()));
        block = pool->blocks.erase(block);
      } else {
        ++block;
      }
    }
  }

  VmmBlock* block = nullptr;
  NCCLCHECK(createBlock(pool, bytes, &block));
  return acquireFromBlock(block, bytes, registeredComm, registration, stream,
                          buffer);
}

ncclResult_t vmmRegister(cocclBufferHandle* buffer,
                         ncclComm_t registeredComm,
                         cocclBufferRegistrationKind registration) {
  return ensureRegistration(static_cast<VmmBlock*>(buffer->block),
                            registeredComm, registration);
}

ncclResult_t vmmRelease(cocclBufferHandle* buffer, cudaStream_t stream) {
  VmmSlice* slice = static_cast<VmmSlice*>(buffer->slice);
  VmmBlock* block = static_cast<VmmBlock*>(buffer->block);
  HIPVMMCHECK(cudaSetDevice(block->cudaDev));
  if (slice->doneEvent == nullptr) {
    HIPVMMCHECK(cudaEventCreateWithFlags(&slice->doneEvent,
                                         cudaEventDisableTiming));
  }
  HIPVMMCHECK(cudaEventRecord(slice->doneEvent, stream));
  slice->state = SliceState::Pending;
  slice->pendingStream = stream;
  return ncclSuccess;
}

ncclResult_t vmmDeregisterComm(VmmPool* pool, ncclComm_t comm) {
  for (auto& block : pool->blocks) {
    for (auto registration = block->registrations.begin();
         registration != block->registrations.end();) {
      if (registration->comm != comm) {
        ++registration;
        continue;
      }
      if (registration->handle != nullptr) {
        NCCLCHECK(deregisterBuffer(&*registration));
        pool->registeredBytes -= registration->bytes;
      }
      registration = block->registrations.erase(registration);
    }
  }
  return ncclSuccess;
}

ncclResult_t vmmDestroy(VmmPool* pool) {
  const size_t virtualBytes = pool->virtualBytes;
  const size_t mappedBytes = pool->mappedBytes;
  const size_t registeredBytes = pool->registeredBytes;
  HIPVMMCHECK(cudaSetDevice(pool->cudaDev));
  HIPVMMCHECK(cudaDeviceSynchronize());
  for (auto& block : pool->blocks) NCCLCHECK(releaseBlock(block.get()));
  pool->blocks.clear();
  INFO(COCCL_MEMORY,
       "COCCL VMM release comm %p virtual %zu mapped %zu registered %zu "
       "remaining_virtual %zu remaining_mapped %zu remaining_registered %zu",
       pool->ownerComm, virtualBytes, mappedBytes, registeredBytes,
       pool->virtualBytes, pool->mappedBytes, pool->registeredBytes);
  return ncclSuccess;
}

}  // namespace coccl_buffer

#endif
