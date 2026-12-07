#include "core/memory/coccl_buffer_internal.h"

#if COCCL_HAVE_VMM

#include "checks.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <stdint.h>
#include <vector>

// P2a workaround (2026-12-06): process-level VA window for the VMM backend.
//
// DTK 26.04 rejects hipMemAddressReserve once a process has ~2 GiB of
// outstanding VA reservations, and the original backend reserved a new range
// per size, keeping every reservation until pool destroy (growBlock even
// reserved before freeing). A growing-size walk therefore crossed the cap at
// 2n8r AllGather 128 MiB/rank even though the live working set was far below
// it.
//
// This window reserves one large range per device (shared by every pool on
// that device) and hands out sub-ranges from it:
//   * no further hipMemAddressReserve (the old path stays available behind
//     buffer.window_bytes = 0);
//   * physical mappings are only ever APPENDED at the high end (mappedEnd);
//     nothing is unmapped or remapped, so the DTK 26.04 copy-engine stale
//     translation (unmap -> remap, see coccl_buffer_vmm.cc) cannot trigger;
//   * a range released by a fully free block returns to a free list and can be
//     reused as-is. Reuse is pure bookkeeping over VA whose pages were never
//     unmapped, so it is not an unmap/remap cycle.
//
// The window lives for the process; mappings are not released at pool destroy
// (multi-comm churn reuses them). This trades per-process physical memory for
// the VA cap and is explicitly a workaround: replace it once the DTK VA limit
// answer arrives (P1) or the chunk planner (P2b) lands.
#define HIPVMMCHECK(cmd)                                                     \
  do {                                                                       \
    hipError_t err_ = (cmd);                                                 \
    if (err_ != hipSuccess) {                                                \
      WARN("HIP VMM window failure %d '%s' at %s:%d", (int)err_,             \
           hipGetErrorString(err_), __FILE__, __LINE__);                     \
      return ncclUnhandledCudaError;                                         \
    }                                                                        \
  } while (false)

#define HIPVMMCHECKIGNORE(cmd)                                               \
  do {                                                                       \
    hipError_t err_ = (cmd);                                                 \
    if (err_ != hipSuccess) {                                                \
      INFO(NCCL_ALL, "%s:%d HIP VMM window failure %d '%s'", __FILE__,       \
           __LINE__, (int)err_, hipGetErrorString(err_));                    \
    }                                                                        \
  } while (false)

namespace coccl_buffer {
namespace {

size_t alignUpTo(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

struct WindowRange {
  size_t offset;
  size_t bytes;
};

}  // namespace

// One per device, process lifetime. `freeRanges` is ascending and coalesced;
// `vaEnd` is the end of the highest range ever handed out; `mappedEnd` is the
// end of the contiguous mapped (and peer-accessible) prefix [base, mappedEnd).
struct VmmWindow {
  int cudaDev = -1;
  void* base = nullptr;
  size_t reserved = 0;
  size_t mappedEnd = 0;
  size_t vaEnd = 0;
  size_t mappedBytes = 0;
  bool exhaustedWarned = false;
  std::vector<WindowRange> freeRanges;
  std::mutex mutex;
};

namespace {

struct WindowRegistry {
  std::mutex mutex;
  std::map<int, std::unique_ptr<VmmWindow>> windows;
};

// Leaked on purpose: pools may be destroyed after static teardown begins, and
// the window outlives every pool anyway.
WindowRegistry& windowRegistry() {
  static WindowRegistry* registry = new WindowRegistry();
  return *registry;
}

ncclResult_t grantPeerAccess(int cudaDev, void* ptr, size_t bytes) {
  int deviceCount = 0;
  HIPVMMCHECK(cudaGetDeviceCount(&deviceCount));
  for (int dev = 0; dev < deviceCount; ++dev) {
    int canAccess = dev == cudaDev;
    if (!canAccess) {
      HIPVMMCHECK(cudaDeviceCanAccessPeer(&canAccess, dev, cudaDev));
    }
    if (!canAccess) continue;

    hipMemAccessDesc access = {};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = dev;
    access.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t err = hipMemSetAccess(ptr, bytes, &access, 1);
    if (err != hipSuccess) {
      WARN("HIP VMM window setAccess failure %d '%s' ptr %p bytes %zu dev %d",
           (int)err, hipGetErrorString(err), ptr, bytes, dev);
      return ncclUnhandledCudaError;
    }
  }
  return ncclSuccess;
}

}  // namespace

VmmWindow* vmmWindowAcquire(int cudaDev, size_t bytes, size_t granularity,
                            size_t chunkBytes, ncclComm_t ownerComm) {
  if (bytes == 0 || granularity == 0) return nullptr;
  WindowRegistry& registry = windowRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto existing = registry.windows.find(cudaDev);
  if (existing != registry.windows.end()) return existing->second.get();

  size_t size = alignUpTo(bytes, granularity);
  const size_t minimum =
      alignUpTo(std::max(chunkBytes, granularity), granularity);
  while (size >= minimum) {
    void* base = nullptr;
    const hipError_t err =
        hipMemAddressReserve(&base, size, granularity, nullptr, 0);
    if (err == hipSuccess) {
      std::unique_ptr<VmmWindow> window(new VmmWindow());
      window->cudaDev = cudaDev;
      window->base = base;
      window->reserved = size;
      VmmWindow* raw = window.get();
      registry.windows[cudaDev] = std::move(window);
      INFO(COCCL_MEMORY,
           "COCCL VMM window comm %p dev %d reserved %zu (requested %zu)",
           ownerComm, cudaDev, size, bytes);
      return raw;
    }
    WARN("COCCL VMM window reservation failed: comm %p dev %d size %zu '%s'; "
         "retrying with half",
         ownerComm, cudaDev, size, hipGetErrorString(err));
    size /= 2;
    size = alignUpTo(size, granularity);
  }
  WARN("COCCL VMM window unavailable: comm %p dev %d requested %zu; "
       "falling back to per-block reservations",
       ownerComm, cudaDev, bytes);
  return nullptr;
}

void* vmmWindowBase(const VmmWindow* window) { return window->base; }

bool vmmWindowCarve(VmmWindow* window, size_t capacity, size_t* offset) {
  std::lock_guard<std::mutex> lock(window->mutex);
  auto& ranges = window->freeRanges;
  for (size_t i = 0; i < ranges.size(); ++i) {
    WindowRange& range = ranges[i];
    if (range.bytes >= capacity) {
      *offset = range.offset;
      if (range.bytes == capacity) {
        ranges.erase(ranges.begin() + i);
      } else {
        range.offset += capacity;
        range.bytes -= capacity;
      }
      return true;
    }
    // A free extent that ends at the bump pointer can grow into the unmapped
    // tail: the VA is contiguous, so this is an append, not a remap.
    if (range.offset + range.bytes == window->vaEnd &&
        range.offset + capacity <= window->reserved) {
      *offset = range.offset;
      window->vaEnd = range.offset + capacity;
      ranges.erase(ranges.begin() + i);
      return true;
    }
  }
  if (window->vaEnd + capacity <= window->reserved) {
    *offset = window->vaEnd;
    window->vaEnd += capacity;
    return true;
  }
  if (!window->exhaustedWarned) {
    window->exhaustedWarned = true;
    WARN("COCCL VMM window exhausted: requested %zu reserved %zu va_used %zu; "
         "falling back to per-block reservations",
         capacity, window->reserved, window->vaEnd);
  }
  return false;
}

void vmmWindowReturn(VmmWindow* window, size_t offset, size_t bytes) {
  if (bytes == 0) return;
  std::lock_guard<std::mutex> lock(window->mutex);
  auto& ranges = window->freeRanges;
  auto position = std::upper_bound(
      ranges.begin(), ranges.end(), offset,
      [](size_t value, const WindowRange& range) {
        return value < range.offset;
      });
  ranges.insert(position, WindowRange{offset, bytes});

  std::vector<WindowRange> merged;
  merged.reserve(ranges.size());
  for (const WindowRange& range : ranges) {
    if (!merged.empty() &&
        merged.back().offset + merged.back().bytes == range.offset) {
      merged.back().bytes += range.bytes;
    } else {
      merged.push_back(range);
    }
  }
  ranges.swap(merged);
}

ncclResult_t vmmWindowEnsureMapped(VmmWindow* window, int cudaDev,
                                   size_t offset, size_t bytes,
                                   const hipMemAllocationProp& prop,
                                   size_t granularity,
                                   size_t* newlyMapped) {
  *newlyMapped = 0;
  std::lock_guard<std::mutex> lock(window->mutex);
  const size_t target = alignUpTo(offset + bytes, granularity);
  if (target <= window->mappedEnd) return ncclSuccess;

  const size_t begin = window->mappedEnd;
  const size_t mapBytes = target - begin;
  hipMemGenericAllocationHandle_t handle = 0;
  HIPVMMCHECK(hipMemCreate(&handle, mapBytes, &prop, 0));
  const hipError_t mapped = hipMemMap(
      static_cast<char*>(window->base) + begin, mapBytes, 0, handle, 0);
  if (mapped != hipSuccess) {
    WARN("HIP VMM window map failure %d '%s' offset %zu bytes %zu", (int)mapped,
         hipGetErrorString(mapped), begin, mapBytes);
    HIPVMMCHECKIGNORE(hipMemRelease(handle));
    return ncclUnhandledCudaError;
  }
  window->mappedEnd = target;
  window->mappedBytes += mapBytes;
  *newlyMapped = mapBytes;

  // [base, target) is one contiguous mapped prefix (mappings are only ever
  // appended), so a single setAccess covers it without holes.
  NCCLCHECK(grantPeerAccess(cudaDev, window->base, target));
  INFO(COCCL_MEMORY,
       "COCCL VMM window mapping dev %d mapped %zu / %zu (+%zu)", cudaDev,
       window->mappedBytes, window->reserved, mapBytes);
  return ncclSuccess;
}

}  // namespace coccl_buffer

#endif
