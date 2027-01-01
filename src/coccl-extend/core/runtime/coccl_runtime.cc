#include "runtime/coccl_runtime.h"
#include "runtime/coccl_group.h"
#include "core/backend/coccl_backend_collectives.h"

#include "core/tuning/coccl_autotune.h"
#include "core/config/coccl_config.h"
#include "core/runtime/coccl_group_internal.h"
#include "core/runtime/coccl_prepared_call.h"
#include "core/runtime/coccl_primitive_dispatch.h"
#include "core/training/coccl_training_assist.h"
#include "collectives.h"
#include "comm.h"
#include "core/compression/compress.h"
#include "debug.h"
#include "group.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

__thread bool callerGuardActive = false;

// P3 WARN-once table. Keys are 64-bit mixes of (comm pointer, operation,
// reason); 0 means empty. Insertion is a single compare_exchange, so the hot
// path takes no lock. The table is fixed-size: with a handful of live comms
// and seven reasons it never fills; if it did, we would fall back to logging
// every time rather than dropping diagnostics.
constexpr int kCocclWarnOnceSlots = 128;
std::atomic<uint64_t> g_warnOnceKeys[kCocclWarnOnceSlots];

uint64_t warnOnceKey(ncclComm_t comm, cocclOperation operation,
                     cocclFallbackReason reason) {
  uint64_t hash = 1469598103934665603ull;  // FNV-1a offset basis
  unsigned char buffer[sizeof(comm) + 2 * sizeof(uint32_t)];
  std::memcpy(buffer, &comm, sizeof(comm));
  uint32_t op = (uint32_t)operation;
  uint32_t why = (uint32_t)reason;
  std::memcpy(buffer + sizeof(comm), &op, sizeof(op));
  std::memcpy(buffer + sizeof(comm) + sizeof(op), &why, sizeof(why));
  for (size_t i = 0; i < sizeof(buffer); ++i) {
    hash ^= buffer[i];
    hash *= 1099511628211ull;  // FNV prime
  }
  return hash == 0 ? 1 : hash;
}

// P9 thread-local plugin rejection evidence.
__thread bool pluginRejectionSeen = false;
__thread char pluginRejectionName[64];

bool floatingDatatypeSupported(ncclDataType_t datatype) {
  if (datatype == ncclFloat16 || datatype == ncclFloat32) return true;
  // RCCL defines RCCL_BFLOAT16 before ncclBfloat16 enters the enum; CUDA
  // builds expose it through the compiler macro. Either way the enum exists,
  // and the dietgpu float codec handles bf16 losslessly (FloatType
  // kBFloat16), so it is a compressible dtype on both platforms.
#if defined(RCCL_BFLOAT16) || defined(__CUDA_BF16_TYPES_EXIST__)
  return datatype == ncclBfloat16;
#else
  return false;
#endif
}

bool compressorDatatypeSupported(ncclDataType_t datatype,
                                 void* compressor) {
  if (floatingDatatypeSupported(datatype)) return true;
  if (datatype != ncclInt8 && datatype != ncclInt32 &&
      datatype != ncclInt64) {
    return false;
  }
  return cocclCompressorSupports(
      compressor, cocclCompressorCapabilityBytewiseLossless);
}

// True when at least one compressor enabled for this call accepts the
// datatype. When every configured compressor rejects it (f64, unsigned
// integers, a non-bytewise codec for emulated integers), no algorithm can
// compress this call and it must go native. Without this check a grouped
// call defers selection to the group drain, where an empty candidate set
// turns into NCCL Error 4.
bool preparedDatatypeSupported(const cocclPreparedCall& prepared) {
  for (size_t i = 0; i < prepared.compressors.handles.size(); ++i) {
    if (prepared.compressors.handles[i] != nullptr &&
        prepared.compressors.datatypeSupported[i]) {
      return true;
    }
  }
  return false;
}

bool shapeSupported(const cocclInfo& info,
                    const cocclOperationDescriptor& descriptor) {
  if (info.count == 0) {
    return false;
  }
  if (info.operation == cocclOperation::SendRecv) {
    return info.func == ncclFuncSend
        ? info.sendbuff != nullptr
        : info.func == ncclFuncRecv && info.recvbuff != nullptr;
  }
  if (info.sendbuff == nullptr || info.recvbuff == nullptr) return false;
  return !cocclOperationHasTrait(
             &descriptor, cocclOperationTraitCountDivisibleByRanks) ||
      info.count % (size_t)info.comm->nRanks == 0;
}

bool totalBytes(const cocclInfo& info,
                const cocclOperationDescriptor& descriptor,
                size_t* bytes) {
  const int typeBytes = ncclTypeSize(info.datatype);
  if (typeBytes <= 0 ||
      info.count > std::numeric_limits<size_t>::max() / (size_t)typeBytes) {
    return false;
  }
  size_t value = info.count * (size_t)typeBytes;
  if (cocclOperationHasTrait(
          &descriptor, cocclOperationTraitScaleBytesByRanks)) {
    if (value > std::numeric_limits<size_t>::max() /
                    (size_t)info.comm->nRanks) {
      return false;
    }
    value *= (size_t)info.comm->nRanks;
  }
  *bytes = value;
  return true;
}

bool tunableCollective(cocclOperation operation) {
  return operation == cocclOperation::AllGather ||
      operation == cocclOperation::ReduceScatter ||
      operation == cocclOperation::AllReduce;
}

void ensureAutotuneModels(ncclComm_t comm) {
  const ncclResult_t result = cocclAutotuneEnsureGlobalModels(comm);
  if (result != ncclSuccess && comm->rank == 0) {
    WARN("COCCL autotune profiling failed with %d; using heuristics", result);
  }
}

bool sendRecvForward(const cocclInfo& info) {
  return info.func == ncclFuncSend
      ? info.comm->rank < info.peer
      : info.comm->rank > info.peer;
}

cocclPolicyKey preparedPolicy(const cocclInfo& info, cocclTrainingRole role) {
  if (info.operation == cocclOperation::SendRecv &&
      role == cocclTrainingRolePipelineParallel) {
    return cocclDirectionalPolicy(cocclOperation::SendRecv,
                                  sendRecvForward(info));
  }
  return cocclDefaultPolicy(info.operation);
}

const char* compressionScopeName(cocclCompressionScope scope) {
  switch (scope) {
    case cocclCompressionScope::Default: return "default";
    case cocclCompressionScope::Intra: return "intra";
    case cocclCompressionScope::Inter: return "inter";
    case cocclCompressionScope::Count: break;
  }
  return "unknown";
}

const char* policyVariantName(cocclPolicyVariant variant) {
  switch (variant) {
    case cocclPolicyVariant::Default: return "default";
    case cocclPolicyVariant::Forward: return "forward";
    case cocclPolicyVariant::Backward: return "backward";
  }
  return "unknown";
}

ncclResult_t prepareCall(const cocclInfo& info,
                         const cocclOperationDescriptor* descriptor,
                         cocclPreparedCall* prepared,
                         size_t* thresholdBytes) {
  prepared->info = info;
  cocclTrainingRole role = cocclTrainingRoleUnknown;
  if (cocclTrainingAssistEnabled()) {
    cocclTrainingClassification classification;
    if (!cocclTrainingAssistQuery(info.comm, &classification) ||
        classification.role == cocclTrainingRoleUnknown) {
      return ncclInvalidUsage;
    }
    role = classification.role;
  }

  const cocclPolicyKey policy = preparedPolicy(info, role);
  for (cocclCompressionScope scope : {
           cocclCompressionScope::Default,
           cocclCompressionScope::Intra,
           cocclCompressionScope::Inter}) {
    cocclResolvedCompressorPolicy resolved = {};
    if (cocclResolveCompressorPolicy(
            role, cocclPolicyForScope(policy, scope),
            &resolved) != ncclSuccess) {
      continue;
    }
    const size_t index = static_cast<size_t>(scope);
    prepared->compressors.handles[index] = resolved.compressor;
    prepared->compressors.datatypeSupported[index] =
        compressorDatatypeSupported(info.datatype, resolved.compressor);
    *thresholdBytes = resolved.thresholdBytes;
    // P3: any scope opting into "auto" switches the whole call to the
    // cost-model gate, so a mixed fixed/auto policy still gets one decision.
    if (resolved.thresholdAuto) {
      prepared->thresholdAuto = true;
      *thresholdBytes = 0;
    }
    INFO(COCCL_RUNTIME,
         "COCCL route comm=%p hash=%llu role=%s operation=%s policy=%s "
         "scope=%s compressor=%s",
         info.comm, (unsigned long long)info.comm->commHash,
         cocclTrainingRoleName(role), descriptor->name,
         policyVariantName(policy.variant), compressionScopeName(scope),
         cocclCompressorDescriptor(resolved.compressor)->name);
  }
  // A later scope could have overwritten the threshold; auto always wins.
  if (prepared->thresholdAuto) *thresholdBytes = 0;
  return prepared->compressors.anyEnabled()
      ? ncclSuccess : ncclInvalidUsage;
}

bool callSupported(const cocclInfo& info,
                   const cocclOperationDescriptor& descriptor) {
  if (info.comm->nRanks <= 1) return false;
  if (cocclOperationHasTrait(&descriptor, cocclOperationTraitReduction) &&
      info.op != ncclSum) {
    return false;
  }
  return shapeSupported(info, descriptor);
}

ncclResult_t routeNativeGroupedCall(
    const cocclInfo& info, bool* isEnqueued) {
  if (ncclGroupDepth == 0 ||
      (info.operation != cocclOperation::SendRecv && !cocclGroupHasPending())) {
    return ncclSuccess;
  }
  NCCLCHECK(cocclGroupEnqueueNative(&info));
  *isEnqueued = true;
  return ncclSuccess;
}

}  // namespace

cocclCallerGuardScope::cocclCallerGuardScope()
    : previous_(callerGuardActive) {
  callerGuardActive = true;
}

cocclCallerGuardScope::~cocclCallerGuardScope() {
  callerGuardActive = previous_;
}

const char* cocclFallbackReasonName(cocclFallbackReason reason) {
  switch (reason) {
    case cocclFallbackThreshold: return "threshold";
    case cocclFallbackThresholdAuto: return "auto-threshold";
    case cocclFallbackUnsupportedShape: return "unsupported-shape";
    case cocclFallbackUnsupportedDatatype: return "unsupported-datatype";
    case cocclFallbackUnavailableAlgorithm: return "unavailable-algorithm";
    case cocclFallbackPluginSize: return "plugin-rejected";
    case cocclFallbackAlgorithmSelection: return "algorithm-selection";
    case cocclFallbackPlanInvalid: return "plan-invalid";
    case cocclFallbackPlanIllegalTransition:
      return "plan-illegal-transition";
    case cocclFallbackPlanUnsupportedOperation:
      return "plan-unsupported-operation";
    case cocclFallbackPlanUnsupportedLayout:
      return "plan-unsupported-layout";
    case cocclFallbackPlanUnsupportedShape:
      return "plan-unsupported-shape";
    case cocclFallbackPlanInvalidLeg: return "plan-invalid-leg";
    case cocclFallbackPlanMissingCompressor:
      return "plan-missing-compressor";
    case cocclFallbackPlanInvalidReduce:
      return "plan-invalid-reduce";
    case cocclFallbackPlanStageOverflow:
      return "plan-stage-overflow";
    case cocclFallbackCount: break;
  }
  return "unknown";
}

bool cocclWarnOnce(ncclComm_t comm, cocclOperation operation,
                   cocclFallbackReason reason) {
  const uint64_t key = warnOnceKey(comm, operation, reason);
  const size_t start = (size_t)(key % kCocclWarnOnceSlots);
  for (size_t i = 0; i < kCocclWarnOnceSlots; ++i) {
    std::atomic<uint64_t>& slot =
        g_warnOnceKeys[(start + i) % kCocclWarnOnceSlots];
    uint64_t current = slot.load(std::memory_order_relaxed);
    if (current == key) return false;
    if (current == 0) {
      if (slot.compare_exchange_strong(current, key,
                                       std::memory_order_relaxed)) {
        return true;
      }
      if (current == key) return false;
    }
  }
  // Full table: never drop a diagnostic because of bookkeeping.
  return true;
}

void cocclWarnFallback(ncclComm_t comm, cocclOperation operation,
                       cocclFallbackReason reason, const char* detail) {
  if (!cocclWarnOnce(comm, operation, reason)) return;
  if (detail != nullptr && detail[0] != '\0') {
    WARN("COCCL native fallback comm=%p op=%d reason=%s: %s",
         (void*)comm, (int)operation, cocclFallbackReasonName(reason), detail);
  } else {
    WARN("COCCL native fallback comm=%p op=%d reason=%s",
         (void*)comm, (int)operation, cocclFallbackReasonName(reason));
  }
}

void cocclMarkPluginRejection(const char* name) {
  pluginRejectionSeen = true;
  if (name == nullptr) name = "unknown";
  std::strncpy(pluginRejectionName, name, sizeof(pluginRejectionName) - 1);
  pluginRejectionName[sizeof(pluginRejectionName) - 1] = '\0';
}

bool cocclTakePluginRejection(char* name, size_t capacity) {
  const bool seen = pluginRejectionSeen;
  if (seen && name != nullptr && capacity != 0) {
    std::strncpy(name, pluginRejectionName, capacity - 1);
    name[capacity - 1] = '\0';
  }
  pluginRejectionSeen = false;
  pluginRejectionName[0] = '\0';
  return seen;
}

void cocclClearPluginRejection() {
  pluginRejectionSeen = false;
  pluginRejectionName[0] = '\0';
}

ncclResult_t cocclEnqueueCheck(const cocclInfo* info, bool* isEnqueued) {
  if (isEnqueued == nullptr) return ncclInvalidArgument;
  *isEnqueued = false;
  if (info == nullptr) return ncclInvalidArgument;

  if (!cocclCompressionEnabled()) return ncclSuccess;
  if (callerGuardActive) {
    // The backend seam re-enters the public nccl* API from inside our own
    // execution/replay paths. That inner call must fall through to the native
    // collective instead of being intercepted a second time; count the hits so
    // a test can assert the guard is actually exercised (M1 acceptance).
    INFO(COCCL_RUNTIME, "COCCL guard: backend call bypassed");
    return ncclSuccess;
  }
  if (info->comm == nullptr) return ncclSuccess;

  cocclTrainingAssistObserve(info);

  const cocclOperationDescriptor* descriptor =
      cocclGetOperationDescriptor(info->operation);
  if (descriptor == nullptr || !callSupported(*info, *descriptor)) {
    cocclWarnFallback(info->comm, info->operation,
                      cocclFallbackUnsupportedShape,
                      "shape or operation not supported by the pipeline");
    return routeNativeGroupedCall(*info, isEnqueued);
  }

  size_t bytes = 0;
  if (!totalBytes(*info, *descriptor, &bytes)) {
    return routeNativeGroupedCall(*info, isEnqueued);
  }

  cocclPreparedCall prepared;
  size_t thresholdBytes = 0;
  if (prepareCall(*info, descriptor, &prepared, &thresholdBytes) != ncclSuccess) {
    return routeNativeGroupedCall(*info, isEnqueued);
  }
  if (prepared.thresholdAuto) {
    const bool allows = cocclAutoThresholdAllowsCompression(prepared, bytes);
    INFO(COCCL_RUNTIME,
         "COCCL auto-threshold comm=%p op=%d bytes=%zu compressed=%d",
         (void*)info->comm, (int)info->operation, bytes, allows ? 1 : 0);
    if (!allows) {
      cocclWarnFallback(info->comm, info->operation,
                        cocclFallbackThresholdAuto,
                        "cost model predicts no benefit at this size/topology");
      return routeNativeGroupedCall(*info, isEnqueued);
    }
  } else if (bytes <= thresholdBytes) {
    cocclWarnFallback(info->comm, info->operation, cocclFallbackThreshold,
                      "message below threshold_bytes");
    return routeNativeGroupedCall(*info, isEnqueued);
  }
  if (!preparedDatatypeSupported(prepared)) {
    cocclWarnFallback(info->comm, info->operation,
                      cocclFallbackUnsupportedDatatype,
                      "no configured compressor supports the datatype");
    return routeNativeGroupedCall(*info, isEnqueued);
  }
  ensureAutotuneModels(info->comm);
  if (tunableCollective(info->operation)) {
    if (ncclGroupDepth == 0 &&
        cocclSelectAlgorithm(&prepared) != ncclSuccess) {
      // P5: previously this returned silently. A communicator whose ranks are
      // spread one-per-node (e.g. TP4 x DP2 gradient RS: 2 ranks, 2 nodes,
      // localRanks=1) is not hierarchical and has no twoshot candidate; the
      // flat/oneshot candidate needs the `default` compressor scope. Without
      // it the candidate set is empty and the call used to fall back to native
      // with no diagnostic, so a whole training run could lose compression.
      char detail[192];
      std::snprintf(detail, sizeof(detail),
                    "no algorithm candidate (ranks=%d nodes=%d local=%d); "
                    "configure the 'default' scope for flat/oneshot or adjust "
                    "the configured algorithm",
                    info->comm->nRanks, info->comm->nNodes,
                    info->comm->localRanks);
      cocclWarnFallback(info->comm, info->operation,
                        cocclFallbackUnavailableAlgorithm, detail);
      return routeNativeGroupedCall(*info, isEnqueued);
    }
  } else if (!cocclPreparedAlgorithmSupported(
                 &prepared, cocclAlgorithmNone)) {
    char detail[192];
    std::snprintf(detail, sizeof(detail),
                  "required compressor scope not configured (ranks=%d "
                  "nodes=%d local=%d)",
                  info->comm->nRanks, info->comm->nNodes,
                  info->comm->localRanks);
    cocclWarnFallback(info->comm, info->operation,
                      cocclFallbackUnavailableAlgorithm, detail);
    return routeNativeGroupedCall(*info, isEnqueued);
  }

  NCCLCHECK(cocclEnqueuePreparedCall(&prepared));
  *isEnqueued = true;
  return ncclSuccess;
}

ncclResult_t cocclEnqueueExplicitCall(
    const cocclInfo* info, cocclAlgorithmKind algorithm) {
  if (info == nullptr || info->comm == nullptr ||
      !cocclCompressionEnabled()) {
    return ncclInvalidUsage;
  }
  const cocclOperationDescriptor* descriptor =
      cocclGetOperationDescriptor(info->operation);
  if (descriptor == nullptr || !callSupported(*info, *descriptor)) {
    return ncclInvalidUsage;
  }

  cocclPreparedCall prepared;
  size_t thresholdBytes = 0;
  NCCLCHECK(prepareCall(*info, descriptor, &prepared, &thresholdBytes));
  ensureAutotuneModels(info->comm);
  prepared.algorithm = algorithm;
  const bool deferSelection = ncclGroupDepth > 0 &&
      algorithm == cocclAlgorithmNone && tunableCollective(info->operation);
  if (!deferSelection && algorithm == cocclAlgorithmNone &&
      tunableCollective(info->operation)) {
    NCCLCHECK(cocclSelectAlgorithm(&prepared));
  }
  if (!deferSelection && !cocclPreparedAlgorithmHasCompression(
          &prepared, prepared.algorithm)) {
    return ncclInvalidUsage;
  }
  if (!deferSelection && !cocclPreparedAlgorithmSupported(
          &prepared, prepared.algorithm)) {
    return ncclGroupDepth > 0
        ? cocclGroupEnqueueNative(info)
        : cocclReplayNativeCall(*info);
  }
  return cocclEnqueuePreparedCall(&prepared);
}

ncclResult_t cocclEnqueuePreparedCall(const cocclPreparedCall* prepared) {
  if (ncclGroupDepth > 0) return cocclGroupEnqueue(prepared);
  return cocclExecutePreparedCall(prepared);
}

ncclResult_t cocclReplayNativeCall(const cocclInfo& info) {
  const bool previous = callerGuardActive;
  callerGuardActive = true;
  const cocclCollectiveConfig config = cocclResolveCollectiveConfig();

  ncclResult_t result = ncclInvalidArgument;
  switch (info.operation) {
    case cocclOperation::AllGather:
      result = cocclBackendAllGather(info.sendbuff, info.recvbuff, info.count,
                             info.datatype, info.comm, info.stream, &config);
      break;
    case cocclOperation::ReduceScatter:
      result = cocclBackendReduceScatter(info.sendbuff, info.recvbuff, info.count,
                                 info.datatype, info.op, info.comm,
                                 info.stream, &config);
      break;
    case cocclOperation::AllReduce:
      result = cocclBackendAllReduce(info.sendbuff, info.recvbuff, info.count,
                             info.datatype, info.op, info.comm, info.stream,
                             &config);
      break;
    case cocclOperation::AllToAll:
      result = cocclBackendAllToAll(info.sendbuff, info.recvbuff, info.count,
                            info.datatype, info.comm, info.stream, &config);
      break;
    case cocclOperation::SendRecv:
      result = info.func == ncclFuncSend
          ? ncclSend(info.sendbuff, info.count, info.datatype, info.peer,
                     info.comm, info.stream)
          : ncclRecv(info.recvbuff, info.count, info.datatype, info.peer,
                     info.comm, info.stream);
      break;
    default:
      break;
  }

  callerGuardActive = previous;
  return result;
}

ncclResult_t cocclExecutePreparedCall(const cocclPreparedCall* prepared) {
  if (prepared == nullptr || !prepared->compressors.anyEnabled()) {
    return ncclInvalidArgument;
  }

  cocclPreparedCall selected;
  if (prepared->algorithm == cocclAlgorithmNone &&
      tunableCollective(prepared->info.operation)) {
    selected = *prepared;
    const ncclResult_t selectResult = cocclSelectAlgorithm(&selected);
    if (selectResult != ncclSuccess) {
      cocclWarnFallback(prepared->info.comm, prepared->info.operation,
                        cocclFallbackAlgorithmSelection,
                        "algorithm selection failed; replaying native");
      INFO(COCCL_RUNTIME,
           "COCCL algorithm selection failed %d for operation %d; "
           "replaying native",
           (int)selectResult, (int)prepared->info.operation);
      return cocclReplayNativeCall(prepared->info);
    }
    prepared = &selected;
  }
  if (!cocclPreparedAlgorithmHasCompression(
          prepared, prepared->algorithm)) {
    return cocclReplayNativeCall(prepared->info);
  }

  const cocclInfo& info = prepared->info;
  // P9: only rejections observed during this prepared call count.
  cocclClearPluginRejection();
  const bool previous = callerGuardActive;
  callerGuardActive = true;

  ncclResult_t result = ncclInvalidArgument;
  switch (info.operation) {
    case cocclOperation::AllGather:
      result = cocclExecuteAllGather(prepared);
      break;
    case cocclOperation::AllToAll:
      result = cocclExecuteAllToAll(prepared);
      break;
    case cocclOperation::ReduceScatter:
      result = cocclExecuteReduceScatter(prepared);
      break;
    case cocclOperation::AllReduce:
      result = cocclExecuteAllReduce(prepared);
      break;
    case cocclOperation::SendRecv:
      result = cocclExecuteSendRecv(prepared);
      break;
    default:
      break;
  }

  callerGuardActive = previous;
  if (result == ncclInvalidUsage) {
    char pluginName[64] = {};
    if (cocclTakePluginRejection(pluginName, sizeof(pluginName))) {
      // P9: the compressor plugin rejected this call's datatype/shape. The
      // pipeline has not produced the user output, so replaying the call
      // natively is safe; warn once per (comm, operation, reason).
      cocclWarnFallback(info.comm, info.operation, cocclFallbackPluginSize,
                        pluginName);
      return cocclReplayNativeCall(prepared->info);
    }
  }
  return result;
}
