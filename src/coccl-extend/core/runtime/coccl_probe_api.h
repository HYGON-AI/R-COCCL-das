// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef COCCL_PROBE_API_H_
#define COCCL_PROBE_API_H_

#include <stddef.h>

#include "nccl.h"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
typedef hipStream_t cocclProbeStream_t;
#else
#include <cuda_runtime.h>
typedef cudaStream_t cocclProbeStream_t;
#endif

#if defined(__GNUC__) || defined(__clang__)
#define COCCL_PROBE_API __attribute__((visibility("default")))
#else
#define COCCL_PROBE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// M3 resident-process probe surface. Pure POD parameters so an external tool
// (tools/probe/coccl_probe.cc) can link against librccl.so directly without
// any public nccl.h or ABI change.

// Lazily split hierarchical sub-communicators (kept resident on the comm).
typedef struct cocclProbeSubComms {
  ncclComm_t intraComm;
  ncclComm_t interComm;
  int nNodes;
  int ranksPerNode;
  int rank;
  int nRanks;
} cocclProbeSubComms;

// Per-leg plan recipe. NULL / "none" for compressorName means the leg carries
// raw wire bytes (no compressor). nativeAlgo: NULL / "auto" / "ring" / "tree".
// agVarlenTransport: NULL / "auto" / "framed_p2p" / "lmax_pad_ring".
// lmaxBreakerRatio <= 0 selects the default 0.98.
typedef struct cocclProbeLegSpec {
  const char* compressorName;
  const char* nativeAlgo;
  const char* agVarlenTransport;
  int rawP2p;
  double lmaxBreakerRatio;
} cocclProbeLegSpec;

// mode: 0 = Native, 1 = OneShot, 2 = TwoShot.
// For single-comm plans (one-shot AG/RS/AR/A2A and flat two-shot AR),
// interLeg is the primary leg spec; intraLeg is the second hierarchy leg for
// two-shot AG/RS. depth >= 1, ringSlots >= 1. sliceBytes == 0 selects depth;
// sliceBytes > 0 takes precedence in cocclRunPipeline.
typedef struct cocclProbePlan {
  int mode;
  cocclProbeLegSpec interLeg;
  cocclProbeLegSpec intraLeg;
  int depth;
  int ringSlots;
  size_t sliceBytes;
} cocclProbePlan;

// op: AG = 0, RS = 1, AR = 2, A2A = 3.
typedef struct cocclProbeCall {
  int op;
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  ncclDataType_t datatype;
  ncclRedOp_t redOp;
  ncclComm_t comm;
  cocclProbeStream_t stream;
} cocclProbeCall;

// action: 0 = QueryBound, 1 = Compress, 2 = Decompress.
// metadataBuf is a device pointer of at least
// sizeof(cocclCompressorFrameMetadata) bytes. scratchBytes is an optional
// output capacity hint for Compress (0 uses the queried bound; a larger value
// only raises the declared capacity). readEncodedBytes != 0 asks Compress to
// synchronize once and report the real per-frame metadata payload size;
// readEncodedBytes == 0 performs zero host synchronization.
typedef struct cocclProbeCodecRequest {
  const char* compressorName;
  int action;
  const void* input;
  void* output;
  void* metadataBuf;
  size_t scratchBytes;
  size_t count;
  ncclDataType_t datatype;
  cocclProbeStream_t stream;
  int readEncodedBytes;
} cocclProbeCodecRequest;

typedef struct cocclProbeCodecResult {
  size_t encodedSizeBound;
  size_t metadataBytes;
  size_t encodedBytes;
  int encoding;
} cocclProbeCodecResult;

COCCL_PROBE_API ncclResult_t cocclProbeGetSubComms(
    ncclComm_t comm, cocclProbeSubComms* out);
COCCL_PROBE_API ncclResult_t cocclProbeResetPlanCaches(ncclComm_t comm);
COCCL_PROBE_API ncclResult_t cocclProbeEnqueueWithPlan(
    const cocclProbeCall* call, const cocclProbePlan* plan);
COCCL_PROBE_API ncclResult_t cocclProbeRunCodec(
    ncclComm_t comm, const cocclProbeCodecRequest* req,
    cocclProbeCodecResult* out);

#ifdef __cplusplus
}
#endif

#endif  // COCCL_PROBE_API_H_
