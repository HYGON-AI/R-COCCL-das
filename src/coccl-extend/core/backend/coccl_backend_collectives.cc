#include "core/backend/coccl_backend_collectives.h"

#include "core/pipeline/coccl_pipeline.h"
#include "runtime/coccl_runtime.h"
#include "comm.h"
#include "collectives.h"
#include "debug.h"
#include "enqueue.h"
#include "info.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

namespace {

bool parseNativeAlgo(const char* text, cocclNativeAlgo* algo) {
  if (text == nullptr || text[0] == '\0') return false;
  if (strcasecmp(text, "auto") == 0) {
    *algo = cocclNativeAlgo::Auto;
    return true;
  }
  if (strcasecmp(text, "ring") == 0) {
    *algo = cocclNativeAlgo::Ring;
    return true;
  }
  if (strcasecmp(text, "tree") == 0) {
    *algo = cocclNativeAlgo::Tree;
    return true;
  }
  return false;
}

bool parseRatio(const char* text, double* ratio) {
  if (text == nullptr || text[0] == '\0') return false;
  errno = 0;
  char* end = nullptr;
  const double value = strtod(text, &end);
  while (end != nullptr && (*end == ' ' || *end == '\t' || *end == '\n')) {
    ++end;
  }
  if (errno != 0 || end == nullptr || *end != '\0' ||
      !isfinite(value) || value <= 0.0 || value > 1.0) {
    return false;
  }
  *ratio = value;
  return true;
}

const char* userAlgoString(const cocclCollectiveConfig* config) {
  if (config == nullptr) return nullptr;
  switch (config->nativeAlgo) {
    case cocclNativeAlgo::Ring: return "RING";
    case cocclNativeAlgo::Tree: return "TREE";
    case cocclNativeAlgo::Auto: break;
  }
  return nullptr;
}

}  // namespace

cocclCollectiveConfig cocclResolveCollectiveConfig() {
  cocclCollectiveConfig config;
  const cocclPipelineConfig& pipeline = cocclGetConfig().pipeline;
  config.nativeAlgo = pipeline.nativeAlgo;
  config.rawP2p = pipeline.rawP2p;
  config.lmaxBreakerRatio = pipeline.lmaxBreakerRatio;

  const char* envAlgo = getenv("COCCL_NATIVE_ALGO");
  if (envAlgo != nullptr && envAlgo[0] != '\0') {
    cocclNativeAlgo parsed = cocclNativeAlgo::Auto;
    if (parseNativeAlgo(envAlgo, &parsed)) {
      config.nativeAlgo = parsed;
    } else {
      WARN("COCCL_NATIVE_ALGO=%s is invalid; using pipeline.native_algo",
           envAlgo);
    }
  }
  const char* envRatio = getenv("COCCL_LMAX_BREAKER_RATIO");
  if (envRatio != nullptr && envRatio[0] != '\0') {
    double parsed = 0.0;
    if (parseRatio(envRatio, &parsed)) {
      config.lmaxBreakerRatio = parsed;
    } else {
      WARN("COCCL_LMAX_BREAKER_RATIO=%s must be in (0.0, 1.0]; keeping "
           "configured ratio", envRatio);
    }
  }
  const char* envRaw = getenv("COCCL_RAW_P2P");
  if (envRaw != nullptr && envRaw[0] != '\0') {
    config.rawP2p = strcmp(envRaw, "0") != 0;
  }
  return config;
}

ncclResult_t cocclBackendAllGather(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config) {
  if (config != nullptr && config->nativeAlgo == cocclNativeAlgo::Ring) {
    struct ncclInfo info = {};
    info.coll = ncclFuncAllGather;
    info.opName = "AllGather";
    info.sendbuff = send;
    info.recvbuff = recv;
    info.count = count;
    info.datatype = datatype;
    info.op = ncclSum;
    info.root = 0;
    info.comm = comm;
    info.stream = stream;
    info.chunkSteps = ALLGATHER_CHUNKSTEPS;
    info.sliceSteps = ALLGATHER_SLICESTEPS;
    info.UserProto = nullptr;
    info.UserAlgo = userAlgoString(config);
    info.UserChannels = 0;
    return ncclEnqueueCheck(&info);
  }
  // RCCL 2.22.3 maps UserAlgo TREE only for AllReduce; safely fall back.
  cocclCallerGuardScope callerGuard;
  return ncclAllGather(send, recv, count, datatype, comm, stream);
}

ncclResult_t cocclBackendAllToAll(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config) {
  // RCCL 2.22.3 AllToAll is grouped Send/Recv (or Pivot) and has no unified
  // collective ncclInfo::UserAlgo path; safely keep the native fallback.
  (void)config;
  cocclCallerGuardScope callerGuard;
  return ncclAllToAll(send, recv, count, datatype, comm, stream);
}

ncclResult_t cocclBackendReduceScatter(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config) {
  if (config != nullptr && config->nativeAlgo == cocclNativeAlgo::Ring) {
    struct ncclInfo info = {};
    info.coll = ncclFuncReduceScatter;
    info.opName = "ReduceScatter";
    info.sendbuff = send;
    info.recvbuff = recv;
    info.count = count;
    info.datatype = datatype;
    info.op = op;
    info.root = 0;
    info.comm = comm;
    info.stream = stream;
    info.chunkSteps = REDUCESCATTER_CHUNKSTEPS;
    info.sliceSteps = REDUCESCATTER_SLICESTEPS;
    info.UserProto = nullptr;
    info.UserAlgo = userAlgoString(config);
    info.UserChannels = 0;
    return ncclEnqueueCheck(&info);
  }
  cocclCallerGuardScope callerGuard;
  return ncclReduceScatter(send, recv, count, datatype, op, comm, stream);
}

ncclResult_t cocclBackendAllReduce(
    const void* send, void* recv, size_t count, ncclDataType_t datatype,
    ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
    const cocclCollectiveConfig* config) {
  if (config != nullptr && config->nativeAlgo != cocclNativeAlgo::Auto) {
    struct ncclInfo info = {};
    info.coll = ncclFuncAllReduce;
    info.opName = "AllReduce";
    info.sendbuff = send;
    info.recvbuff = recv;
    info.count = count;
    info.datatype = datatype;
    info.op = op;
    info.root = 0;
    info.comm = comm;
    info.stream = stream;
    info.chunkSteps = ALLREDUCE_CHUNKSTEPS;
    info.sliceSteps = ALLREDUCE_SLICESTEPS;
    info.UserProto = nullptr;
    info.UserAlgo = userAlgoString(config);
    info.UserChannels = 0;
    return ncclEnqueueCheck(&info);
  }
  cocclCallerGuardScope callerGuard;
  return ncclAllReduce(send, recv, count, datatype, op, comm, stream);
}

void cocclBackendAllGatherCtaBounds(
    ncclComm_t, size_t, int*, int*) {
  // RCCL 2.22.3 does not expose the 2.27 CTA-bound controls; keep the seam,
  // leave the out-parameters untouched (callers treat them as optional).
}

ncclResult_t cocclBackendCommSplit(
    ncclComm_t parent, int color, int key, ncclComm_t* child) {
  return ncclCommSplit(parent, color, key, child, nullptr);
}

cocclBufferRegistrationKind cocclBackendStageRegistration(
    ncclComm_t, const cocclPipelineStage& stage, bool framed) {
  // Same policy as COCCL 2.27: single-node unframed AllGather/ReduceScatter
  // stages ask for a symmetric window. RCCL 2.22.3 has no window API, so the
  // memory layer downgrades the request to ncclCommRegister (see PLAN §5).
  ncclComm_t comm = stage.comm;
  const bool symmetric =
      !framed && comm != nullptr && comm->nNodes == 1 &&
      (stage.kind == cocclPipelineStageAllGather ||
       stage.kind == cocclPipelineStageReduceScatter);
  return symmetric ? cocclBufferRegistrationKind::Symmetric
                   : cocclBufferRegistrationKind::Ordinary;
}
