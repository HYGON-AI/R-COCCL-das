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
