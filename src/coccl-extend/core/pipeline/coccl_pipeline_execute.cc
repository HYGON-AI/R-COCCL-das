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
    if (resources->streams[phase] != nullptr) {
      (void)cudaStreamDestroy(resources->streams[phase]);
    }
  }
  if (resources->inputReady != nullptr) {
    (void)cudaEventDestroy(resources->inputReady);
  }
  for (int slot = 0; slot < kCocclPipelineRawRingSlots; ++slot) {
    if (resources->inputRawConsumed[slot] != nullptr) {
      (void)cudaEventDestroy(resources->inputRawConsumed[slot]);
    }
    if (resources->outputRawConsumed[slot] != nullptr) {
      (void)cudaEventDestroy(resources->outputRawConsumed[slot]);
    }
  }
  for (int slot = 0; slot < 2; ++slot) {
    if (resources->ringExchangeDone[slot] != nullptr) {
      (void)cudaEventDestroy(resources->ringExchangeDone[slot]);
    }
    if (resources->ringDecodeDone[slot] != nullptr) {
      (void)cudaEventDestroy(resources->ringDecodeDone[slot]);
    }
  }
  if (resources->frameResources.sendMetadata != nullptr) {
    (void)cudaFreeHost(resources->frameResources.sendMetadata);
  }
  if (resources->frameResources.recvMetadata != nullptr) {
    (void)cudaFreeHost(resources->frameResources.recvMetadata);
  }
  free(resources->frameResources.exchanges);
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
  for (int phase = 0; phase < kCocclPipelinePhysicalStages; ++phase) {
    const int priority = phase == cocclPipelinePhasePack ||
            phase == cocclPipelinePhaseUnpack
        ? leastPriority
        : greatestPriority;
    cudaError_t cudaResult = cudaStreamCreateWithPriority(
        &resources->streams[phase], cudaStreamNonBlocking, priority);
    if (cudaResult != cudaSuccess) {
      destroyResources(resources);
      return ncclUnhandledCudaError;
    }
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
  for (int slot = 0; slot < kCocclPipelineRawRingSlots; ++slot) {
    if (cudaEventCreateWithFlags(resources->inputRawConsumed + slot,
                                 cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(resources->outputRawConsumed + slot,
                                 cudaEventDisableTiming) != cudaSuccess) {
      destroyResources(resources);
      return ncclUnhandledCudaError;
    }
  }
  for (int slot = 0; slot < 2; ++slot) {
    if (cudaEventCreateWithFlags(resources->ringExchangeDone + slot,
                                 cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(resources->ringDecodeDone + slot,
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

// P2b frame ring: the last framed AllGather of a depth-1 pipeline keeps only
// `ringFrames` frames of its receive temp. Wave w sends this rank's frame w to
// every peer and gathers every peer's frame w into slots (w%waves)*nRanks+peer,
// then decodes those frames straight into the caller's output. Covering all
// peers per wave is required: the p2p connections are established lazily per
// pair, and a pair whose two directions land in different groups deadlocks in
// ncclTransportP2pSetup.
ncclResult_t runRingedGatherDecode(
    const cocclPipelineContext& context,
    const cocclPipelineWorkspace& workspace,
    cocclPipelineResources* resources,
    const cocclPipelineStageContext& stageContext,
    int stage, int ringFrames, cocclPipelineEdge* edge) {
  const cocclPipelineStage* pipelineStage = context.spec->stages + stage;
  const cocclPipelineStageOutput output =
      stageOutput(context, workspace, stage, 0);
  const cocclPipelineStageOutput decodedOutput =
      stageOutput(context, workspace, stage + 1, 0);
  const size_t chunks = edge->logicalChunks;
  const size_t stride = output.frameStrideBytes;
  const size_t chunkBytes = stageContext.rawSliceBytes;
  const int* owners = stageContext.outputChunkOwner;
  if (resources == nullptr || pipelineStage->comm == nullptr ||
      pipelineStage->comm->nRanks <= 0 || output.ptr == nullptr ||
      output.frameMetadata == nullptr || decodedOutput.ptr == nullptr ||
      edge->compressor == nullptr || stride == 0 || chunkBytes == 0 ||
      chunks == 0) {
    return ncclInvalidUsage;
  }
  const size_t nRanks = (size_t)pipelineStage->comm->nRanks;
  if (ringFrames <= 0 || (size_t)ringFrames % nRanks != 0) {
    return ncclInvalidUsage;
  }
  const size_t waves = (size_t)ringFrames / nRanks;
  if (waves == 0 || waves >= chunks) {
    return ncclInvalidUsage;
  }
  const cudaStream_t exchangeStream = context.spec->stream;
  const cudaStream_t decodeStream =
      resources->streams[cocclPipelinePhaseUnpack];
  // Every frame's metadata is exchanged and read once; the waves only touch
  // the payload slots.
  NCCLCHECK(cocclPreparePipelineFrameExchange(
      &stageContext, pipelineStage, edge, &output, exchangeStream));
  NCCLCHECK(cocclReadPipelineFrameMetadata(
      &stageContext, pipelineStage, edge, &output, exchangeStream));

  for (size_t wave = 0; wave < chunks; ++wave) {
    const size_t buffer = wave % waves;
    if (wave >= waves) {
      CUDACHECK(cudaStreamWaitEvent(
          exchangeStream,
          resources->ringDecodeDone[(wave - waves) % 2], 0));
    }
    NCCLCHECK(cocclCommitPipelineFrameExchangeWave(
        &stageContext, pipelineStage, edge, &output, exchangeStream,
        ringFrames, (int)waves, (int)wave));
    CUDACHECK(cudaEventRecord(
        resources->ringExchangeDone[wave % 2], exchangeStream));
    CUDACHECK(cudaStreamWaitEvent(
        decodeStream, resources->ringExchangeDone[wave % 2], 0));
    const size_t slotBase = buffer * nRanks;
    for (size_t peer = 0; peer < nRanks; ++peer) {
      const size_t frame = peer * chunks + wave;
      const cocclCompressorView frameView = {
          static_cast<char*>(output.ptr) + (slotBase + peer) * stride,
          stride, stride, stride, 1, edge->datatype,
          output.frameMetadata + frame, stride};
      const size_t owner = owners == nullptr ? frame : (size_t)owners[frame];
      cocclCompressorView decoded = {
          static_cast<char*>(decodedOutput.ptr) + owner * chunkBytes,
          chunkBytes, chunkBytes, stageContext.rawSliceCount, 1,
          stageContext.rawDatatype, nullptr, 0};
      NCCLCHECK(ncclDecompress(edge->compressor, frameView, &decoded,
                               decodeStream, &stageContext.compressorScope));
    }
    CUDACHECK(cudaEventRecord(
        resources->ringDecodeDone[wave % 2], decodeStream));
  }
  CUDACHECK(cudaStreamWaitEvent(
      exchangeStream, resources->ringDecodeDone[(chunks - 1) % 2], 0));

  // The fused stage produces the same edge the plain AllGather stage would.
  edge->ptr = decodedOutput.ptr;
  edge->bytes = chunks * nRanks * chunkBytes;
  edge->totalElements = stageContext.rawSliceCount * chunks * nRanks;
  edge->datatype = stageContext.rawDatatype;
  edge->logicalChunks = chunks * nRanks;
  edge->compressor = nullptr;
  edge->frameMetadata = nullptr;
  edge->frameStrideBytes = 0;
  return ncclSuccess;
}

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
    const int tempIndex = context.plan.stageOutputTemp[stage];
    const int ringFrames =
        tempIndex >= 0 ? context.plan.temps[tempIndex].ringFrames : 0;
    if (ringFrames > 0 && stage + 2 == context.spec->stageCount) {
      NCCLCHECK(runRingedGatherDecode(
          context, workspace, resources, stageContext, stage, ringFrames,
          &edge));
      ++stage;  // the trailing Decompress is fused into the wave loop
      continue;
    }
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

inline ncclResult_t packSlice(
    const cocclPipelineContext& context,
    const cocclPipelineWorkspace& workspace,
    cocclPipelineResources* resources,
    const cocclPipelineStageContext& stageContext,
    int slice, bool reusesInputRaw, cocclPipelineEdge* edge) {
  const int rawSlot = slice % kCocclPipelineRawRingSlots;
  if (reusesInputRaw && slice >= kCocclPipelineRawRingSlots) {
    CUDACHECK(cudaStreamWaitEvent(
        resources->streams[cocclPipelinePhasePack],
        resources->inputRawConsumed[rawSlot], 0));
  }
  const cocclPipelineStage pack = cocclPipelinePack();
  const cocclPipelineStageOutput packOutput = {
      tempPtr(context, workspace, slice,
              context.plan.inputStagingTemp),
      edge->bytes, nullptr, 0};
  NCCLCHECK(runStage(
      &stageContext, &pack, edge, &packOutput,
      resources->streams[cocclPipelinePhasePack]));
  NCCLCHECK(recordPhase(resources, cocclPipelinePhasePack, slice));
  return ncclSuccess;
}

inline ncclResult_t unpackSlice(
    const cocclPipelineContext& context, cocclPipelineResources* resources,
    const cocclPipelineStageContext& stageContext, int slice,
    int finalStagePhase, bool reusesOutputRaw, cocclPipelineEdge* edge) {
  const int rawSlot = slice % kCocclPipelineRawRingSlots;
  NCCLCHECK(waitForPhase(resources, cocclPipelinePhaseUnpack,
                          finalStagePhase, slice));
  const cocclPipelineStage unpack = cocclPipelineUnpack();
  const cocclPipelineStageOutput unpackOutput = {
      static_cast<char*>(context.spec->output) +
          context.slices[slice].byteOffset,
      edge->bytes, nullptr, 0};
  NCCLCHECK(runStage(
      &stageContext, &unpack, edge, &unpackOutput,
      resources->streams[cocclPipelinePhaseUnpack]));
  if (reusesOutputRaw) {
    CUDACHECK(cudaEventRecord(
        resources->outputRawConsumed[rawSlot],
        resources->streams[cocclPipelinePhaseUnpack]));
  }
  if (slice == context.depth - 1) {
    NCCLCHECK(recordPhase(resources, cocclPipelinePhaseUnpack, slice));
  }
  return ncclSuccess;
}

ncclResult_t runFramedOverlap(
    const cocclPipelineContext& context,
    const cocclPipelineWorkspace& workspace,
    cocclPipelineResources* resources) {
  const int finalStagePhase =
      cocclPipelinePhaseFirstStage + context.spec->stageCount - 1;
  const bool stagesInput = context.plan.inputStagingTemp >= 0;
  CUDACHECK(cudaEventRecord(resources->inputReady, context.spec->stream));
  CUDACHECK(cudaStreamWaitEvent(
      resources->streams[stagesInput ? cocclPipelinePhasePack
                                    : cocclPipelinePhaseFirstStage],
      resources->inputReady, 0));
  const bool reusesInputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.inputStagingTemp >= 0;
  const bool reusesOutputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.outputStagingTemp >= 0;

  for (int slice = 0; slice < context.depth; ++slice) {
    const cocclPipelineStageContext stageContext =
        stageContextForSlice(context, slice);
    const int rawSlot = slice % kCocclPipelineRawRingSlots;
    cocclPipelineEdge& edge = resources->slices[slice].edge;
    edge = inputEdge(context, slice);
    if (stagesInput) {
      NCCLCHECK(packSlice(
          context, workspace, resources, stageContext, slice,
          reusesInputRaw, &edge));
    }

    const int phase = cocclPipelinePhaseFirstStage;
    if (stagesInput) {
      NCCLCHECK(waitForPhase(
          resources, phase, cocclPipelinePhasePack, slice));
    }
    const cocclPipelineStageOutput output =
        stageOutput(context, workspace, 0, slice);
    NCCLCHECK(runStage(
        &stageContext, context.spec->stages, &edge, &output,
        resources->streams[phase]));
    if (reusesInputRaw) {
      CUDACHECK(cudaEventRecord(
          resources->inputRawConsumed[rawSlot],
          resources->streams[phase]));
    }
    NCCLCHECK(recordPhase(resources, phase, slice));
  }

  for (int stage = 1; stage < context.spec->stageCount; ++stage) {
    const int phase = cocclPipelinePhaseFirstStage + stage;
    const int previousPhase = phase - 1;
    const bool variable = cocclPipelineStageUsesFrameExchange(
        context.spec->stages[stage], resources->slices[0].edge);
    const bool finalStage = stage + 1 == context.spec->stageCount;

    if (variable) {
      for (int slice = 0; slice < context.depth; ++slice) {
        const cocclPipelineStageContext stageContext =
            stageContextForSlice(context, slice);
        NCCLCHECK(waitForPhase(
            resources, phase, previousPhase, slice));
        resources->slices[slice].output =
            stageOutput(context, workspace, stage, slice);
        NCCLCHECK(cocclPreparePipelineFrameExchange(
            &stageContext, context.spec->stages + stage,
            &resources->slices[slice].edge, &resources->slices[slice].output,
            resources->streams[phase]));
      }
      for (int slice = 0; slice < context.depth; ++slice) {
        const cocclPipelineStageContext stageContext =
            stageContextForSlice(context, slice);
        NCCLCHECK(cocclCommitPipelineFrameExchange(
            &stageContext, context.spec->stages + stage,
            &resources->slices[slice].edge, &resources->slices[slice].output,
            resources->streams[phase]));
        NCCLCHECK(recordPhase(resources, phase, slice));
      }
      continue;
    }

    for (int slice = 0; slice < context.depth; ++slice) {
      const cocclPipelineStageContext stageContext =
          stageContextForSlice(context, slice);
      const int rawSlot = slice % kCocclPipelineRawRingSlots;
      NCCLCHECK(waitForPhase(
          resources, phase, previousPhase, slice));
      if (reusesOutputRaw && finalStage &&
          slice >= kCocclPipelineRawRingSlots) {
        CUDACHECK(cudaStreamWaitEvent(
            resources->streams[phase],
            resources->outputRawConsumed[rawSlot], 0));
      }
      cocclPipelineEdge& edge = resources->slices[slice].edge;
      const cocclPipelineStageOutput output =
          stageOutput(context, workspace, stage, slice);
      NCCLCHECK(runStage(
          &stageContext, context.spec->stages + stage,
          &edge, &output, resources->streams[phase]));
      NCCLCHECK(recordPhase(resources, phase, slice));

      if (finalStage && context.plan.outputStagingTemp >= 0) {
        NCCLCHECK(unpackSlice(
            context, resources, stageContext, slice, phase,
            reusesOutputRaw, &edge));
      }
    }
  }

  const int completionPhase = context.plan.outputStagingTemp >= 0
      ? cocclPipelinePhaseUnpack : finalStagePhase;
  CUDACHECK(cudaStreamWaitEvent(
      context.spec->stream,
      resources->events[completionPhase][context.depth - 1], 0));
  return ncclSuccess;
}

ncclResult_t runOverlap(const cocclPipelineContext& context,
                        const cocclPipelineWorkspace& workspace,
                        cocclPipelineResources* resources) {
  const int finalStagePhase =
      cocclPipelinePhaseFirstStage + context.spec->stageCount - 1;
  const bool stagesInput = context.plan.inputStagingTemp >= 0;
  CUDACHECK(cudaEventRecord(resources->inputReady, context.spec->stream));
  CUDACHECK(cudaStreamWaitEvent(
      resources->streams[stagesInput ? cocclPipelinePhasePack
                                    : cocclPipelinePhaseFirstStage],
      resources->inputReady, 0));
  const bool reusesInputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.inputStagingTemp >= 0;
  const bool reusesOutputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.outputStagingTemp >= 0;

  for (int slice = 0; slice < context.depth; ++slice) {
    const cocclPipelineStageContext stageContext =
        stageContextForSlice(context, slice);
    const int rawSlot = slice % kCocclPipelineRawRingSlots;
    cocclPipelineEdge edge = inputEdge(context, slice);

    if (stagesInput) {
      NCCLCHECK(packSlice(
          context, workspace, resources, stageContext, slice,
          reusesInputRaw, &edge));
    }

    for (int stage = 0; stage < context.spec->stageCount; ++stage) {
      const int phase = cocclPipelinePhaseFirstStage + stage;
      if (stage != 0 || stagesInput) {
        NCCLCHECK(waitForPhase(resources, phase, phase - 1, slice));
      }
      const bool finalStage = stage + 1 == context.spec->stageCount;
      if (reusesOutputRaw && finalStage &&
          slice >= kCocclPipelineRawRingSlots) {
        CUDACHECK(cudaStreamWaitEvent(
            resources->streams[phase],
            resources->outputRawConsumed[rawSlot], 0));
      }
      const cocclPipelineStageOutput output =
          stageOutput(context, workspace, stage, slice);
      NCCLCHECK(runStage(
          &stageContext, context.spec->stages + stage, &edge,
          &output, resources->streams[phase]));
      if (reusesInputRaw && stage == 0) {
        CUDACHECK(cudaEventRecord(
            resources->inputRawConsumed[rawSlot],
            resources->streams[phase]));
      }
      NCCLCHECK(recordPhase(resources, phase, slice));
    }

    if (context.plan.outputStagingTemp >= 0) {
      NCCLCHECK(unpackSlice(
          context, resources, stageContext, slice, finalStagePhase,
          reusesOutputRaw, &edge));
    }
  }

  const int completionPhase = context.plan.outputStagingTemp >= 0
      ? cocclPipelinePhaseUnpack : finalStagePhase;
  CUDACHECK(cudaStreamWaitEvent(
      context.spec->stream,
      resources->events[completionPhase][context.depth - 1], 0));
  return ncclSuccess;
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
  const bool singleNode = spec->ownerComm->localRanks ==
      spec->ownerComm->nRanks;
  // Raw boundary copies cost more than slice overlap recovers on one node.
  const cocclPipelineConfig& config = cocclGetConfig().pipeline;
  const bool serialFixedLayout =
      singleNode && !pipelineUsesFramedCompressor(spec);
  if (serialFixedLayout || !config.autoDepth) {
    return cocclRunPipelineWithLayout(
        spec, serialFixedLayout ? 1 : config.depth, 0,
        kCocclPipelineMaxDepth);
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
