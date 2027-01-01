#ifndef COCCL_BACKEND_COLLECTIVES_H_
#define COCCL_BACKEND_COLLECTIVES_H_

#include "nccl.h"

#include <stddef.h>
#include <stdint.h>

#include "core/config/coccl_config.h"
#include "core/memory/coccl_buffer_management.h"

struct cocclPipelineStage;

// Only the controls used by COCCL's internal stages, not the public NCCL config.
struct cocclCollectiveConfig {
  int minCTAs = NCCL_CONFIG_UNDEF_INT;
  int maxCTAs = NCCL_CONFIG_UNDEF_INT;
  int CTAPolicy = NCCL_CONFIG_UNDEF_INT;
  uint64_t userProfilerTag = 0;
  cocclNativeAlgo nativeAlgo = cocclNativeAlgo::Auto;
  cocclAllGatherTransport agVarlenTransport =
      cocclAllGatherTransport::FramedP2p;
  // True when a per-stage config explicitly selected agVarlenTransport;
  // otherwise the pipeline spec / COCCL_AG_VARLEN_TRANSPORT default wins.
  bool agVarlenTransportSet = false;
  bool rawP2p = false;
  double lmaxBreakerRatio = 0.98;
};

// Resolve the process pipeline config plus runtime environment overrides
// (COCCL_NATIVE_ALGO, COCCL_LMAX_BREAKER_RATIO) for a stage.
cocclCollectiveConfig cocclResolveCollectiveConfig();

ncclResult_t cocclBackendAllGather(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config = nullptr);
ncclResult_t cocclBackendAllToAll(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config = nullptr);
ncclResult_t cocclBackendReduceScatter(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config = nullptr);
ncclResult_t cocclBackendAllReduce(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config = nullptr);
void cocclBackendAllGatherCtaBounds(
    ncclComm_t comm, size_t bytes, int* minCTAs, int* maxCTAs);
ncclResult_t cocclBackendCommSplit(
    ncclComm_t parent, int color, int key, ncclComm_t* child);
cocclBufferRegistrationKind cocclBackendStageRegistration(
    ncclComm_t owner, const cocclPipelineStage& stage, bool framed);

#endif
