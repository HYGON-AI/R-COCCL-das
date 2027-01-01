#ifndef COCCL_RUNTIME_H_
#define COCCL_RUNTIME_H_

#include "runtime/coccl_operation.h"
#include "device.h"
#include "nccl.h"

// Parameters captured at the public NCCL boundary. Runtime routing and
// grouped replay use this single representation.
struct cocclInfo {
  const void* sendbuff = nullptr;
  void* recvbuff = nullptr;
  size_t count = 0;
  ncclDataType_t datatype = ncclNumTypes;
  ncclRedOp_t op = ncclSum;
  int peer = 0;
  ncclFunc_t func = ncclNumFuncs;
  cocclOperation operation = cocclOperation::Count;
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;
};

ncclResult_t cocclEnqueueCheck(const cocclInfo* info, bool* isEnqueued);
ncclResult_t cocclReplayNativeCall(const cocclInfo& info);

// RAII guard for the thread-local callerGuardActive flag. Entering the guard
// marks the current thread as executing COCCL-internal native work so any
// re-entrant public nccl* call falls through to the native collective instead
// of being intercepted a second time. The previous state is restored on exit.
// Copy is disabled so the flag cannot be saved/restored twice by accident.
class cocclCallerGuardScope {
 public:
  cocclCallerGuardScope();
  ~cocclCallerGuardScope();
  cocclCallerGuardScope(const cocclCallerGuardScope&) = delete;
  cocclCallerGuardScope& operator=(const cocclCallerGuardScope&) = delete;

 private:
  bool previous_;
};

// Why a call was routed to the native collective instead of the pipeline.
// P3 (2026-12-06): each (comm, operation, reason) triple warns exactly once so
// a training run with many small buckets does not flood the log.
enum cocclFallbackReason {
  cocclFallbackThreshold = 0,
  cocclFallbackThresholdAuto,
  cocclFallbackUnsupportedShape,
  cocclFallbackUnsupportedDatatype,
  cocclFallbackUnavailableAlgorithm,
  cocclFallbackPluginSize,
  cocclFallbackAlgorithmSelection,
  // M2.2 cocclPlan compiler fallbacks. They identify why a declarative plan
  // could not be lowered to the existing pipeline stage list; callers replay
  // the native RCCL collective after seeing one of these.
  cocclFallbackPlanInvalid,
  cocclFallbackPlanIllegalTransition,
  cocclFallbackPlanUnsupportedOperation,
  cocclFallbackPlanUnsupportedLayout,
  cocclFallbackPlanUnsupportedShape,
  cocclFallbackPlanInvalidLeg,
  cocclFallbackPlanMissingCompressor,
  cocclFallbackPlanInvalidReduce,
  cocclFallbackPlanStageOverflow,
  // Common spelling aliases kept adjacent to the canonical names above.
  cocclFallbackIllegalStateTransition =
      cocclFallbackPlanIllegalTransition,
  cocclFallbackUnsupportedLayout = cocclFallbackPlanUnsupportedLayout,
  cocclFallbackStageOverflow = cocclFallbackPlanStageOverflow,
  cocclFallbackCount,
};

const char* cocclFallbackReasonName(cocclFallbackReason reason);

// Lock-free: at most one WARN per (comm, operation, reason). Returns true when
// this call is the first sighting and the caller should log.
bool cocclWarnOnce(ncclComm_t comm, cocclOperation operation,
                   cocclFallbackReason reason);
void cocclWarnFallback(ncclComm_t comm, cocclOperation operation,
                       cocclFallbackReason reason, const char* detail);

// P9: thread-local evidence that a compressor plugin rejected the call it was
// asked to perform (getEncodedSizeBound or execute returned ncclInvalidUsage).
// The prepared-call dispatcher consumes it to fall back to native instead of
// surfacing Error 5 to the application. Other error codes still propagate.
void cocclMarkPluginRejection(const char* name);
bool cocclTakePluginRejection(char* name, size_t capacity);
void cocclClearPluginRejection();

#endif
