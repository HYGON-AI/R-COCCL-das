#include "core/pipeline/coccl_pipeline_execution.h"

#include "core/config/coccl_config.h"
#include "core/tuning/coccl_autotune_pipeline.h"
#include "comm.h"
#include "core/compression/compress.h"

#include <stdlib.h>

#include <chrono>
#include <map>
#include <new>
#include <vector>

using namespace cocclPipelineInternal;

namespace {

// COCCL_PIPELINE_TRACE=1 prints one host-time line per pipeline stage.
// Diagnostic only, and deliberately synchronise-free: a device synchronise
// between framed-exchange stages deadlocks on this stack, so the numbers show
// host-side stall time (including blocking waits inside p2p), not GPU time.
bool pipelineTraceEnabled() {
  static const bool enabled = [] {
    const char* value = getenv("COCCL_PIPELINE_TRACE");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

struct cocclPipelineTraceEntry {
  int stageKind;
  double ms;
};

thread_local std::vector<cocclPipelineTraceEntry> traceEntries;

// COCCL_STAGE_GPU_TIME=1 records a CUDA event pair around every stage so the
// flush prints per-stage device milliseconds.  Diagnostic only: it allocates
// two events per stage per call and synchronises in flushStageGpuTime().
struct cocclPipelineGpuTraceEntry {
  int stageKind;
  cudaEvent_t start;
  cudaEvent_t end;
};

thread_local std::vector<cocclPipelineGpuTraceEntry> gpuTraceEntries;

bool stageGpuTimeEnabled() {
  static const bool enabled = [] {
    const char* value = getenv("COCCL_STAGE_GPU_TIME");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

const char* stageKindName(int kind) {
  static const char* names[] = {
      "compress", "alltoall", "allgather", "decompreducecomp",
      "decompressreduce", "decompress", "reducescatter", "pack", "unpack",
      "sendrecv"};
  return kind >= 0 && kind < kCocclPipelineStageKindCount
      ? names[kind] : "?";
}

double hostNowMs() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(
      clock::now().time_since_epoch()).count();
}

ncclResult_t runStage(const cocclPipelineStageContext* context,
                      const cocclPipelineStage* stage,
                      cocclPipelineEdge* edge,
                      const cocclPipelineStageOutput* output,
                      cudaStream_t stream) {
  const bool trace = pipelineTraceEnabled();
  const bool timed = stageGpuTimeEnabled();
  const double start = trace ? hostNowMs() : 0.0;
  cocclPipelineGpuTraceEntry entry = {(int)stage->kind, nullptr, nullptr};
  if (timed &&
      (cudaEventCreate(&entry.start) != cudaSuccess ||
       cudaEventCreate(&entry.end) != cudaSuccess)) {
    return ncclUnhandledCudaError;
  }
  if (timed) (void)cudaEventRecord(entry.start, stream);
  const ncclResult_t result =
      cocclExecutePipelineStage(context, stage, edge, output, stream);
  if (timed) (void)cudaEventRecord(entry.end, stream);
  if (trace) traceEntries.push_back({(int)stage->kind, hostNowMs() - start});
  if (timed) gpuTraceEntries.push_back(entry);
  return result;
}

void flushStageGpuTime(const cocclPipelineSpec* spec, const char* driver,
                       int depth) {
  if (!stageGpuTimeEnabled() || gpuTraceEntries.empty()) return;
  double total = 0.0;
  for (const cocclPipelineGpuTraceEntry& entry : gpuTraceEntries) {
    float ms = 0.0f;
    if (cudaEventSynchronize(entry.end) == cudaSuccess) {
      (void)cudaEventElapsedTime(&ms, entry.start, entry.end);
    }
    total += ms;
    WARN("COCCL gpu %s driver=%s depth=%d stage=%s %.3f ms", spec->name,
         driver, depth, stageKindName(entry.stageKind), ms);
    (void)cudaEventDestroy(entry.start);
    (void)cudaEventDestroy(entry.end);
  }
  WARN("COCCL gpu %s driver=%s depth=%d TOTAL %.3f ms", spec->name, driver,
       depth, total);
  gpuTraceEntries.clear();
}

void flushTrace(const cocclPipelineSpec* spec, const char* driver, int depth) {
  if (!pipelineTraceEnabled() || traceEntries.empty()) return;
  double total = 0.0;
  for (const cocclPipelineTraceEntry& entry : traceEntries) {
    total += entry.ms;
  }
  INFO(NCCL_COLL, "COCCL trace %s driver=%s depth=%d TOTAL %.3f ms",
       spec->name, driver, depth, total);
  for (const cocclPipelineTraceEntry& entry : traceEntries) {
    INFO(NCCL_COLL, "COCCL trace %s stage=%s %.3f ms", spec->name,
         stageKindName(entry.stageKind), entry.ms);
  }
  traceEntries.clear();
}

thread_local std::map<ncclComm_t, cocclPipelineResources*> resourcesByComm;

void destroyResources(cocclPipelineResources* resources) {
  for (int phase = 0; phase < kCocclPipelinePhysicalStages; ++phase) {
    for (int slice = 0; slice < resources->depth; ++slice) {
      if (resources->events[phase][slice] != nullptr) {
        (void)cudaEventDestroy(resources->events[phase][slice]);
      }
    }
  }
  if (resources->commStream != nullptr) {
    (void)cudaStreamDestroy(resources->commStream);
  }
  if (resources->codecStream != nullptr) {
    (void)cudaStreamDestroy(resources->codecStream);
  }
  if (resources->inputReady != nullptr) {
    (void)cudaEventDestroy(resources->inputReady);
  }
  for (int slot = 0; slot < kCocclMaxRingSlots; ++slot) {
    if (resources->inputRawConsumed[slot] != nullptr) {
      (void)cudaEventDestroy(resources->inputRawConsumed[slot]);
    }
    if (resources->outputRawConsumed[slot] != nullptr) {
      (void)cudaEventDestroy(resources->outputRawConsumed[slot]);
    }
    cocclPipelineFrameResources& frames = resources->frameResources;
    if (frames.sendMetadata[slot] != nullptr) {
      (void)cudaFreeHost(frames.sendMetadata[slot]);
    }
    if (frames.recvMetadata[slot] != nullptr) {
      (void)cudaFreeHost(frames.recvMetadata[slot]);
    }
    free(frames.exchanges[slot]);
    if (frames.lmaxScratch[slot] != nullptr) {
      (void)cudaFree(frames.lmaxScratch[slot]);
    }
    if (frames.lmaxHost[slot] != nullptr) {
      (void)cudaFreeHost(frames.lmaxHost[slot]);
    }
    if (frames.lmaxExpandBuf[slot] != nullptr) {
      (void)cudaFree(frames.lmaxExpandBuf[slot]);
    }
    for (unsigned char* retired : frames.lmaxExpandRetired[slot]) {
      (void)cudaFree(retired);
    }
    if (frames.evEnc[slot] != nullptr) {
      (void)cudaEventDestroy(frames.evEnc[slot]);
    }
    if (frames.evMetaCopy[slot] != nullptr) {
      (void)cudaEventDestroy(frames.evMetaCopy[slot]);
    }
    if (frames.evPayloadDone[slot] != nullptr) {
      (void)cudaEventDestroy(frames.evPayloadDone[slot]);
    }
    if (frames.evSlotFree[slot] != nullptr) {
      (void)cudaEventDestroy(frames.evSlotFree[slot]);
    }
  }
  delete resources;
}

ncclResult_t createResources(cocclPipelineResources** output) {
  cocclPipelineResources* resources =
      new (std::nothrow) cocclPipelineResources();
  if (resources == nullptr) return ncclSystemError;
  *resources = {};
  resources->depth = kCocclPipelineMaxDepth;

  int leastPriority = 0;
  int greatestPriority = 0;
  CUDACHECK(cudaDeviceGetStreamPriorityRange(&leastPriority,
                                              &greatestPriority));
  cudaError_t cudaResult = cudaStreamCreateWithPriority(
      &resources->commStream, cudaStreamNonBlocking, greatestPriority);
  if (cudaResult != cudaSuccess) {
    destroyResources(resources);
    return ncclUnhandledCudaError;
  }
  cudaResult = cudaStreamCreateWithPriority(
      &resources->codecStream, cudaStreamNonBlocking, leastPriority);
  if (cudaResult != cudaSuccess) {
    destroyResources(resources);
    return ncclUnhandledCudaError;
  }
  for (int phase = 0; phase < kCocclPipelinePhysicalStages; ++phase) {
    for (int slice = 0; slice < resources->depth; ++slice) {
      cudaResult = cudaEventCreateWithFlags(
          &resources->events[phase][slice], cudaEventDisableTiming);
      if (cudaResult != cudaSuccess) {
        destroyResources(resources);
        return ncclUnhandledCudaError;
      }
    }
  }
  if (cudaEventCreateWithFlags(&resources->inputReady,
                               cudaEventDisableTiming) != cudaSuccess) {
    destroyResources(resources);
    return ncclUnhandledCudaError;
  }
  for (int slot = 0; slot < kCocclMaxRingSlots; ++slot) {
    if (cudaEventCreateWithFlags(resources->inputRawConsumed + slot,
                                 cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(resources->outputRawConsumed + slot,
                                 cudaEventDisableTiming) != cudaSuccess) {
      destroyResources(resources);
      return ncclUnhandledCudaError;
    }
    cocclPipelineFrameResources& frames = resources->frameResources;
    if (cudaEventCreateWithFlags(&frames.evEnc[slot],
                                 cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&frames.evMetaCopy[slot],
                                 cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&frames.evPayloadDone[slot],
                                 cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&frames.evSlotFree[slot],
                                 cudaEventDisableTiming) != cudaSuccess) {
      destroyResources(resources);
      return ncclUnhandledCudaError;
    }
  }
  *output = resources;
  return ncclSuccess;
}

ncclResult_t findOrCreateResources(ncclComm_t comm,
                                   cocclPipelineResources** output) {
  auto found = resourcesByComm.find(comm);
  if (found != resourcesByComm.end()) {
    *output = found->second;
    return ncclSuccess;
  }

  cocclPipelineResources* resources = nullptr;
  // Auto slice selection may choose a different depth for each message.
  ncclResult_t result = createResources(&resources);
  if (result == ncclSuccess) {
    resourcesByComm.emplace(comm, resources);
    *output = resources;
  }
  return result;
}

bool pipelineUsesFramedCompressor(const cocclPipelineSpec* spec) {
  for (int stage = 0; stage < spec->stageCount; ++stage) {
    if (spec->stages[stage].kind == cocclPipelineStageSendRecv) {
      return true;
    }
    if (spec->stages[stage].compressor != nullptr &&
        cocclCompressorSupports(
            spec->stages[stage].compressor,
            cocclCompressorCapabilityFramed)) {
      return true;
    }
  }
  return false;
}

struct cocclPipelineCommunicationComm {
  ncclComm_t comm;
  cocclBufferRegistrationKind registration;
};

int collectCommunicationComms(
    const cocclPipelineSpec* spec, bool framed,
    cocclPipelineCommunicationComm* comms) {
  int count = 0;
  for (int stage = 0; stage < spec->stageCount; ++stage) {
    const cocclPipelineStage& pipelineStage = spec->stages[stage];
    ncclComm_t comm = pipelineStage.comm;
    if (comm == nullptr) continue;

    const cocclBufferRegistrationKind registration =
        cocclBackendStageRegistration(spec->ownerComm, pipelineStage, framed);
    const bool symmetric =
        registration != cocclBufferRegistrationKind::Ordinary;

    int existing = 0;
    while (existing < count && comms[existing].comm != comm) ++existing;
    if (existing == count) {
      comms[count++] = {comm, registration};
    } else if (symmetric) {
      comms[existing].registration = registration;
    }
  }
  return count;
}

}  // namespace

ncclResult_t cocclPipelineInternal::releaseExecution(cocclPipelineExecution* execution,
                              cudaStream_t stream) {
  const ncclResult_t raw =
      cocclReleaseBuffer(&execution->rawWorkspace, stream);
  const ncclResult_t core =
      cocclReleaseBuffer(&execution->coreWorkspace, stream);
  return raw == ncclSuccess ? core : raw;
}

ncclResult_t cocclPipelineInternal::prepareExecution(
    const cocclPipelineSpec* spec, int requestedDepth,
    size_t targetSliceBytes, int maxDepth,
    cocclPipelineExecution* execution) {
  *execution = {};
  if (targetSliceBytes == 0) {
    NCCLCHECK(cocclPreparePipeline(
        spec, requestedDepth, &execution->context));
  } else {
    NCCLCHECK(cocclPreparePipelineForSlice(
        spec, targetSliceBytes, maxDepth, &execution->context));
  }

  cocclPipelineCommunicationComm
      communicationComms[kCocclPipelineExplicitStages] = {};
  const bool framed = pipelineUsesFramedCompressor(spec);
  const int communicationCommCount = collectCommunicationComms(
      spec, framed, communicationComms);
  ncclResult_t result = cocclGetBufferForComm(
      spec->ownerComm, communicationComms[0].comm,
      execution->context.plan.registeredBytes,
      communicationComms[0].registration, spec->stream,
      &execution->coreWorkspace);
  if (result != ncclSuccess) return result;
  for (int i = 1; i < communicationCommCount; ++i) {
    result = cocclRegisterBufferForComm(
        &execution->coreWorkspace, communicationComms[i].comm,
        communicationComms[i].registration);
    if (result != ncclSuccess) {
      (void)releaseExecution(execution, spec->stream);
      return result;
    }
  }

  if (execution->context.plan.rawBytes != 0) {
    result = cocclGetUnregisteredBuffer(
        spec->ownerComm, execution->context.plan.rawBytes,
        spec->stream, &execution->rawWorkspace);
    if (result != ncclSuccess) {
      (void)releaseExecution(execution, spec->stream);
      return result;
    }
  }
  execution->workspace = {
      execution->coreWorkspace.ptr, execution->rawWorkspace.ptr};

  if (execution->context.depth > 1 || framed) {
    result = findOrCreateResources(
        spec->ownerComm, &execution->resources);
    if (result != ncclSuccess) {
      (void)releaseExecution(execution, spec->stream);
      return result;
    }
    execution->context.stageContext.frameResources =
        &execution->resources->frameResources;
  }
  return ncclSuccess;
}

namespace {

ncclResult_t runSerial(const cocclPipelineContext& context,
                       const cocclPipelineWorkspace& workspace,
                       cocclPipelineResources* resources) {
  cocclPipelineEdge edge = inputEdge(context, 0);
  const cocclPipelineStageContext stageContext =
      stageContextForSlice(context, 0);
  if (context.plan.inputStagingTemp >= 0) {
    const cocclPipelineStage pack = cocclPipelinePack();
    const cocclPipelineStageOutput output = {
        tempPtr(context, workspace, 0, context.plan.inputStagingTemp),
        edge.bytes, nullptr, 0};
    NCCLCHECK(runStage(
        &stageContext, &pack, &edge, &output,
        context.spec->stream));
  }
  for (int stage = 0; stage < context.spec->stageCount; ++stage) {
    const cocclPipelineStageOutput output =
        stageOutput(context, workspace, stage, 0);
    NCCLCHECK(runStage(
        &stageContext, context.spec->stages + stage, &edge,
        &output, context.spec->stream));
  }
  if (context.plan.outputStagingTemp >= 0) {
    const cocclPipelineStage unpack = cocclPipelineUnpack();
    const cocclPipelineStageOutput output = {
        static_cast<char*>(context.spec->output) +
            context.slices[0].byteOffset,
        edge.bytes, nullptr, 0};
    NCCLCHECK(runStage(
        &stageContext, &unpack, &edge, &output,
        context.spec->stream));
  }
  return ncclSuccess;
}

bool stageIsCommunication(const cocclPipelineStage& stage) {
  switch (stage.kind) {
    case cocclPipelineStageAllToAll:
    case cocclPipelineStageAllGather:
    case cocclPipelineStageReduceScatter:
    case cocclPipelineStageSendRecv:
      return true;
    default:
      return false;
  }
}

// Records evEnc after the codec prefix (implicit Pack plus leading local codec
// stages) has been submitted on codecStream. Writes the first explicit stage
// not covered by the prefix through prefixEndOut.
ncclResult_t scheduleSlicePrefix(const cocclPipelineContext& context,
                                 const cocclPipelineWorkspace& workspace,
                                 cocclPipelineResources* resources, int slice,
                                 int* prefixEndOut) {
  const int slot = slice % context.ringSlots;
  cocclPipelineStageContext stageContext = stageContextForSlice(context, slice);
  cocclPipelineEdge& edge = resources->slices[slice].edge;
  edge = inputEdge(context, slice);
  if (slice >= context.ringSlots) {
    CUDACHECK(cudaStreamWaitEvent(resources->codecStream,
                                  resources->frameResources.evSlotFree[slot],
                                  0));
  }
  if (context.plan.inputStagingTemp >= 0) {
    const cocclPipelineStage pack = cocclPipelinePack();
    const cocclPipelineStageOutput output = {
        tempPtr(context, workspace, slice, context.plan.inputStagingTemp),
        edge.bytes, nullptr, 0};
    NCCLCHECK(runStage(&stageContext, &pack, &edge, &output,
                       resources->codecStream));
  }
  int stage = 0;
  while (stage < context.spec->stageCount &&
         !stageIsCommunication(context.spec->stages[stage])) {
    const cocclPipelineStageOutput output =
        stageOutput(context, workspace, stage, slice);
    NCCLCHECK(runStage(&stageContext, context.spec->stages + stage, &edge,
                       &output, resources->codecStream));
    ++stage;
  }
  CUDACHECK(cudaEventRecord(resources->frameResources.evEnc[slot],
                            resources->codecStream));
  *prefixEndOut = stage;
  return ncclSuccess;
}

// Rolling dual-stream Lookahead: codecStream runs only local GPU compute and
// device copies; commStream is the sole stream issuing NCCL/RCCL operations,
// always in globally increasing (slice, stage) order. No cudaStreamSynchronize
// appears inside the slice loop: metadata D2H waits a per-slot event instead.
ncclResult_t runDualStreamOverlap(
    const cocclPipelineContext& context,
    const cocclPipelineWorkspace& workspace,
    cocclPipelineResources* resources) {
  const int sliceCount = context.depth;
  const int stageCount = context.spec->stageCount;
  bool prefixScheduled[kCocclPipelineMaxDepth] = {};
  int prefixEnd[kCocclPipelineMaxDepth] = {};

  CUDACHECK(cudaEventRecord(resources->inputReady, context.spec->stream));
  CUDACHECK(cudaStreamWaitEvent(resources->codecStream,
                                resources->inputReady, 0));

  NCCLCHECK(scheduleSlicePrefix(
      context, workspace, resources, 0, &prefixEnd[0]));
  prefixScheduled[0] = true;

  int lastCommStage = -1;
  for (int stage = stageCount - 1; stage >= 0; --stage) {
    if (stageIsCommunication(context.spec->stages[stage])) {
      lastCommStage = stage;
      break;
    }
  }

  for (int slice = 0; slice < sliceCount; ++slice) {
    const int slot = slice % context.ringSlots;
    cocclPipelineStageContext stageContext =
        stageContextForSlice(context, slice);
    if (!prefixScheduled[slice]) {
      NCCLCHECK(scheduleSlicePrefix(
          context, workspace, resources, slice, &prefixEnd[slice]));
      prefixScheduled[slice] = true;
    }

    // One-slice lookahead: queue slice+1 Pack/Compress before the host blocks
    // on this slice's metadata copy. Only safe when slots don't alias.
    if (context.ringSlots >= 2 && slice + 1 < sliceCount &&
        !prefixScheduled[slice + 1]) {
      NCCLCHECK(scheduleSlicePrefix(
          context, workspace, resources, slice + 1, &prefixEnd[slice + 1]));
      prefixScheduled[slice + 1] = true;
    }

    cocclPipelineEdge& edge = resources->slices[slice].edge;
    bool codecWaitedPayload = false;
    const int firstStage = prefixEnd[slice];
    for (int stage = firstStage; stage < stageCount; ++stage) {
      const cocclPipelineStage& pipelineStage = context.spec->stages[stage];
      const int phase = cocclPipelinePhaseFirstStage + stage;
      const cocclPipelineStageOutput output =
          stageOutput(context, workspace, stage, slice);
      const bool comm = stageIsCommunication(pipelineStage);
      cudaStream_t stream = comm ? resources->commStream
                                 : resources->codecStream;
      if (stage == firstStage) {
        CUDACHECK(cudaStreamWaitEvent(
            stream, resources->frameResources.evEnc[slot], 0));
      } else if (comm) {
        CUDACHECK(cudaStreamWaitEvent(stream,
                                      resources->events[phase - 1][slice], 0));
      } else if (stage > lastCommStage) {
        // Trailing codec suffix waits for all payload communication.
        if (!codecWaitedPayload) {
          CUDACHECK(cudaStreamWaitEvent(
              resources->codecStream,
              resources->frameResources.evPayloadDone[slot], 0));
          codecWaitedPayload = true;
        }
      } else {
        // Codec between communication stages chains after the previous leg.
        CUDACHECK(cudaStreamWaitEvent(
            resources->codecStream,
            resources->events[phase - 1][slice], 0));
      }
      NCCLCHECK(runStage(&stageContext, &pipelineStage, &edge, &output,
                         stream));
      CUDACHECK(cudaEventRecord(resources->events[phase][slice], stream));
      if (comm && stage == lastCommStage) {
        CUDACHECK(cudaEventRecord(
            resources->frameResources.evPayloadDone[slot],
            resources->commStream));
      }
    }

    if (context.plan.outputStagingTemp >= 0) {
      if (lastCommStage >= 0 && !codecWaitedPayload) {
        CUDACHECK(cudaStreamWaitEvent(
            resources->codecStream,
            resources->frameResources.evPayloadDone[slot], 0));
        codecWaitedPayload = true;
      }
      const cocclPipelineStage unpack = cocclPipelineUnpack();
      const cocclPipelineStageOutput output = {
          static_cast<char*>(context.spec->output) +
              context.slices[slice].byteOffset,
          edge.bytes, nullptr, 0};
      NCCLCHECK(runStage(&stageContext, &unpack, &edge, &output,
                         resources->codecStream));
    }
    if (lastCommStage >= 0 && !codecWaitedPayload) {
      // No suffix stage: still order slot release after payload completion.
      CUDACHECK(cudaStreamWaitEvent(
          resources->codecStream,
          resources->frameResources.evPayloadDone[slot], 0));
    }
    CUDACHECK(cudaEventRecord(resources->frameResources.evSlotFree[slot],
                              resources->codecStream));
  }

  const int finalSlot = (sliceCount - 1) % context.ringSlots;
  CUDACHECK(cudaStreamWaitEvent(
      context.spec->stream,
      resources->frameResources.evSlotFree[finalSlot], 0));
  return ncclSuccess;
}

ncclResult_t runFramedOverlap(
    const cocclPipelineContext& context,
    const cocclPipelineWorkspace& workspace,
    cocclPipelineResources* resources) {
  return runDualStreamOverlap(context, workspace, resources);
}

ncclResult_t runOverlap(const cocclPipelineContext& context,
                        const cocclPipelineWorkspace& workspace,
                        cocclPipelineResources* resources) {
  return runDualStreamOverlap(context, workspace, resources);
}

}  // namespace

static ncclResult_t cocclRunPipelineWithLayout(
    const cocclPipelineSpec* spec, int requestedDepth,
    size_t targetSliceBytes, int maxDepth) {
  CUDACHECK(cudaSetDevice(spec->ownerComm->cudaDev));
  cocclPipelineExecution execution = {};
  NCCLCHECK(prepareExecution(
      spec, requestedDepth, targetSliceBytes, maxDepth, &execution));
  cocclPipelineContext& context = execution.context;
  const bool framed = pipelineUsesFramedCompressor(spec);
  const char* driver = "serial";
  ncclResult_t result = ncclSuccess;
  if (context.depth == 1) {
    result = runSerial(context, execution.workspace, execution.resources);
  } else if (framed) {
    driver = "framed-overlap";
    result = runFramedOverlap(
        context, execution.workspace, execution.resources);
  } else {
    driver = "overlap";
    result = runOverlap(context, execution.workspace, execution.resources);
  }

  if (result == ncclSuccess) {
    flushTrace(spec, driver, context.depth);
    flushStageGpuTime(spec, driver, context.depth);
  }
  if (result != ncclSuccess) (void)cudaDeviceSynchronize();
  const ncclResult_t release = releaseExecution(&execution, spec->stream);
  return result == ncclSuccess ? release : result;
}

ncclResult_t cocclRunPipeline(const cocclPipelineSpec* spec) {
  const cocclPipelineConfig& config = cocclGetConfig().pipeline;
  if (spec->sliceBytes > 0) {
    return cocclRunPipelineWithLayout(
        spec, 1, spec->sliceBytes, kCocclPipelineMaxDepth);
  }
  if (spec->depth > 0) {
    return cocclRunPipelineWithLayout(
        spec, spec->depth, 0, kCocclPipelineMaxDepth);
  }
  if (!config.autoDepth) {
    return cocclRunPipelineWithLayout(
        spec, config.depth, 0, kCocclPipelineMaxDepth);
  }
  const cocclPipelineTuningDecision tuning =
      cocclAutotunePipelineLayout(spec);
  return cocclRunPipelineWithLayout(
      spec, 1, tuning.targetSliceBytes, tuning.maxDepth);
}

ncclResult_t cocclRunPipelineSerial(const cocclPipelineSpec* spec) {
  return cocclRunPipelineWithLayout(
      spec, 1, 0, kCocclPipelineMaxDepth);
}

ncclResult_t cocclPipelineCommDestroy(ncclComm_t comm) {
  cocclAutotunePipelineCommDestroy(comm);
  auto found = resourcesByComm.find(comm);
  if (found != resourcesByComm.end()) {
    cocclPipelineResources* resources = found->second;
    resourcesByComm.erase(found);
    destroyResources(resources);
  }
  return ncclSuccess;
}
