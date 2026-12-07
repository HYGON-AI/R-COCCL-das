#ifndef COCCL_BUFFER_INTERNAL_H_
#define COCCL_BUFFER_INTERNAL_H_

#include "core/memory/coccl_buffer_management.h"

#include "comm.h"

#include <cuda.h>
#include <list>
#include <map>
#include <memory>
#include <vector>

// The COCCL VMM backend is HIP-only in this port: coccl_buffer_vmm.cc uses the
// HIP VMM runtime API directly (hipMemAddressReserve/Create/Map/SetAccess).
// V0 verified it on DTK 26.04 / gfx936.
#if defined(__HIP_PLATFORM_AMD__)
#define COCCL_HAVE_VMM 1
#include <hip/hip_runtime_api.h>
#else
#define COCCL_HAVE_VMM 0
#endif

// COCCL 2.27 registers scalable single-node buffers as NCCL symmetric windows
// (ncclCommWindowRegister + NCCL_WIN_COLL_SYMMETRIC). RCCL 2.22.3 predates the
// window API, so a Symmetric request downgrades to the ordinary
// ncclCommRegister path. The guard keeps the 2.27 structure for a future RCCL.
#if defined(NCCL_WIN_COLL_SYMMETRIC)
#define COCCL_HAVE_WINDOW 1
#else
#define COCCL_HAVE_WINDOW 0
#endif

namespace coccl_buffer {

constexpr size_t kBufferAlignment = 256;

enum class SliceState {
  Free,
  InUse,
  Pending,
};

enum class BufferBackend {
  Legacy,
  Vmm,
};

struct BufferBlock {
  explicit BufferBlock(BufferBackend value) : backend(value) {}
  BufferBackend backend;
};

inline size_t alignUp(size_t value) {
  return (value + kBufferAlignment - 1) / kBufferAlignment *
      kBufferAlignment;
}

struct LegacyBlock;

struct LegacySlice {
  size_t offset = 0;
  size_t bytes = 0;
  SliceState state = SliceState::Free;
  cudaEvent_t doneEvent = nullptr;
  cudaStream_t pendingStream = nullptr;
  LegacyBlock* block = nullptr;
};

// One registration of a block range with one communicator. `window` is only
// populated where the runtime exposes ncclCommWindowRegister; otherwise a
// Symmetric request is satisfied by `handle` (plain ncclCommRegister) and
// `kind` still records Symmetric so a later Symmetric request does not try to
// upgrade again.
struct BufferRegistration {
  ncclComm_t comm = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;
  void* handle = nullptr;
#if COCCL_HAVE_WINDOW
  ncclWindow_t window = nullptr;
#endif
  cocclBufferRegistrationKind kind = cocclBufferRegistrationKind::Ordinary;
};

struct LegacyBlock : BufferBlock {
  LegacyBlock() : BufferBlock(BufferBackend::Legacy) {}
  int cudaDev = -1;
  void* ptr = nullptr;
  size_t capacity = 0;
  std::list<LegacySlice> slices;
  std::map<ncclComm_t, BufferRegistration> registrations;
};

#if COCCL_HAVE_VMM

struct VmmBlock;
struct VmmWindow;

struct VmmSlice {
  size_t offset = 0;
  size_t bytes = 0;
  SliceState state = SliceState::Free;
  cudaEvent_t doneEvent = nullptr;
  cudaStream_t pendingStream = nullptr;
  VmmBlock* block = nullptr;
};

// A VA range of a VMM block that currently has physical backing. `offset` is
// relative to block->ptr and both ends are aligned to the allocation
// granularity; slices are only 256 B aligned, so a mapping can extend past the
// slice that triggered it and can span slice boundaries.
struct VmmMapping {
  size_t offset = 0;
  size_t bytes = 0;
  CUmemGenericAllocationHandle handle = 0;
};

struct VmmBlock : BufferBlock {
  VmmBlock() : BufferBlock(BufferBackend::Vmm) {}
  struct VmmPool* pool = nullptr;
  int cudaDev = -1;
  void* ptr = nullptr;
  size_t capacity = 0;
  std::vector<VmmMapping> mappings;  // ascending by offset
  size_t mappedBytes = 0;
  // Set once the block's VA has been backed by physical pages (and therefore
  // handed to the GPU and to peer mappings). A block with everMapped must
  // never be re-grown: growBlock() would unmap and re-reserve the VA, and the
  // DTK 26.04 stack keeps stale translations for a remapped address (CE reads
  // and writes then land on the old physical pages; COCCL sees cross-peer
  // frame duplication in AllReduce after two grows, see vmmAcquire()).
  bool everMapped = false;
  // P2a workaround (2026-12-06): when the pool owns a process-level VA window,
  // a block is a range of that one reservation instead of its own
  // hipMemAddressReserve. Mappings are appended to the window and never
  // released; the block only owns VA range bookkeeping (windowOffset/capacity).
  VmmWindow* window = nullptr;
  size_t windowOffset = 0;
  bool windowBacked = false;
  std::list<VmmSlice> slices;
  std::vector<BufferRegistration> registrations;  // tracked, never registered
};

struct VmmPool {
  ncclComm_t ownerComm = nullptr;
  int cudaDev = -1;
  CUdevice cuDev = 0;
  size_t granularity = 0;
  size_t chunkBytes = 0;     // capacity alignment / minimum block size
  size_t mapChunkBytes = 0;  // batch size of one hipMemCreate + hipMemMap
  size_t virtualBytes = 0;   // reserved VA span
  size_t mappedBytes = 0;    // physically backed bytes across all blocks
  size_t registeredBytes = 0;
  size_t retentionHighBytes = 0;
  size_t retentionTargetBytes = 0;
  bool gpuDirectRdma = false;
  // P2a workaround (2026-12-06): one process-level VA window per device,
  // shared by every pool on that device. When non-null, blocks are carved from
  // it; when null the original per-block reservation/growth path is used.
  VmmWindow* window = nullptr;
  std::list<std::unique_ptr<VmmBlock>> blocks;
};

#endif

struct BufferBackendOps;

struct CommBufferPool {
  ncclComm_t ownerComm = nullptr;
  int cudaDev = -1;
  BufferBackend backend = BufferBackend::Legacy;
  const BufferBackendOps* ops = nullptr;
  // Set only for `auto`: the first VMM acquire is the real probe. If it fails,
  // this communicator falls back to legacy and the VMM pool is torn down.
  bool canFallback = false;
  size_t totalBytes = 0;
  std::list<std::unique_ptr<LegacyBlock>> blocks;
#if COCCL_HAVE_VMM
  VmmPool vmm;
#endif
};

// Registration helpers shared by both backends. On this platform `Symmetric`
// downgrades to ncclCommRegister (see COCCL_HAVE_WINDOW).
ncclResult_t registerBuffer(ncclComm_t comm, void* ptr, size_t bytes,
                            cocclBufferRegistrationKind requested,
                            BufferRegistration* registration);
ncclResult_t upgradeRegistration(
    BufferRegistration* registration,
    cocclBufferRegistrationKind requested);
ncclResult_t deregisterBuffer(BufferRegistration* registration);
bool registrationSatisfies(const BufferRegistration& registration,
                           cocclBufferRegistrationKind requested);

ncclResult_t legacyAcquire(CommBufferPool* pool, ncclComm_t registeredComm,
                           cocclBufferRegistrationKind registration,
                           size_t bytes, cudaStream_t stream,
                           cocclBufferHandle* buffer);
ncclResult_t legacyRegister(cocclBufferHandle* buffer,
                            ncclComm_t registeredComm,
                            cocclBufferRegistrationKind registration);
ncclResult_t legacyRelease(cocclBufferHandle* buffer, cudaStream_t stream);
ncclResult_t legacyDeregisterComm(CommBufferPool* pool, ncclComm_t comm);
ncclResult_t legacyDestroy(CommBufferPool* pool);

#if COCCL_HAVE_VMM

// P2a workaround helpers (coccl_buffer_window.cc). One VA reservation per
// device, shared by every pool on that device; mappings are only appended.
// `window_bytes = 0` in the buffer config disables the window and keeps the
// original per-block reservation path.
VmmWindow* vmmWindowAcquire(int cudaDev, size_t bytes, size_t granularity,
                            size_t chunkBytes, ncclComm_t ownerComm);
void* vmmWindowBase(const VmmWindow* window);
bool vmmWindowCarve(VmmWindow* window, size_t capacity, size_t* offset);
void vmmWindowReturn(VmmWindow* window, size_t offset, size_t bytes);
ncclResult_t vmmWindowEnsureMapped(VmmWindow* window, int cudaDev,
                                   size_t offset, size_t bytes,
                                   const hipMemAllocationProp& prop,
                                   size_t granularity, size_t* newlyMapped);

ncclResult_t vmmInit(VmmPool* pool, ncclComm_t ownerComm, bool eager,
                     bool* available);
ncclResult_t vmmAcquire(VmmPool* pool, ncclComm_t registeredComm,
                        cocclBufferRegistrationKind registration,
                        size_t bytes, cudaStream_t stream,
                        cocclBufferHandle* buffer);
ncclResult_t vmmRegister(cocclBufferHandle* buffer,
                         ncclComm_t registeredComm,
                         cocclBufferRegistrationKind registration);
ncclResult_t vmmRelease(cocclBufferHandle* buffer, cudaStream_t stream);
// Completion-aware reclaim: promote finished slices to Free and release
// fully-free mappings back to the driver down to retentionTargetBytes when the
// pool is over retentionHighBytes.
ncclResult_t vmmMaintain(VmmPool* pool);
ncclResult_t vmmDeregisterComm(VmmPool* pool, ncclComm_t comm);
ncclResult_t vmmDestroy(VmmPool* pool);

#endif

// Per-communicator backend operations. The pool records which table it uses;
// buffer handles dispatch through block->backend. Legacy remains the default.
struct BufferBackendOps {
  ncclResult_t (*acquire)(CommBufferPool* pool, ncclComm_t registeredComm,
                          cocclBufferRegistrationKind registration,
                          size_t bytes, cudaStream_t stream,
                          cocclBufferHandle* buffer);
  ncclResult_t (*registerBuffer)(cocclBufferHandle* buffer,
                                 ncclComm_t registeredComm,
                                 cocclBufferRegistrationKind registration);
  ncclResult_t (*release)(cocclBufferHandle* buffer, cudaStream_t stream);
  ncclResult_t (*deregisterComm)(CommBufferPool* pool, ncclComm_t comm);
  ncclResult_t (*maintain)(CommBufferPool* pool);
  ncclResult_t (*destroy)(CommBufferPool* pool);
};

const BufferBackendOps* bufferBackendOps(BufferBackend backend);
const char* bufferBackendLabel(BufferBackend backend);

}  // namespace coccl_buffer

#endif
