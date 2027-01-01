// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "probe_common.h"
#include "core/runtime/coccl_probe_api.h"

#include <chrono>
#include <limits>
#include <sstream>

__global__ void gateDelayKernel(unsigned long long cycles) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const unsigned long long start = clock64();
    while (clock64() - start < cycles) {}
  }
}

namespace {

struct Options {
  std::string mode = "basis";
  std::string basisScope = "all";
  std::string gradFile;
  std::string planFile = "-";
  std::string outFile;
  int warmup = 2;
  int iters = 10;
  size_t maxBytes = 128ull << 20;
  int verify = 1;
};

struct Context {
  int rank = 0, nRanks = 1, localRank = 0, device = 0;
  ncclComm_t world = nullptr;
  cocclProbeSubComms sub = {};
  hipStream_t stream = nullptr, codecStream = nullptr, commStream = nullptr;
  void *dSend = nullptr, *dRecv = nullptr, *dRef = nullptr;
  void *dCodecOut = nullptr, *dCodecDec = nullptr, *dMeta = nullptr;
  size_t capacity = 0;
  FILE* out = nullptr;
  ProbeSample sample;
  unsigned long long gateCycles = 0;
};

double minOf(std::vector<double> values) {
  return values.empty() ? 0.0 : *std::min_element(values.begin(), values.end());
}

double p90Of(std::vector<double> values) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  const size_t rank = (size_t)std::ceil(0.90 * (double)n);
  return values[std::min(rank, n) - 1];
}

// One-shot calibration of gateDelayKernel on ctx.stream to ~2.0 ms of spinning.
void calibrateGate(Context& ctx) {
  const unsigned long long probeCycles = 20000000ull;
  gateDelayKernel<<<1, 1, 0, ctx.stream>>>(probeCycles);
  HIP_CK(hipStreamSynchronize(ctx.stream));
  hipEvent_t a, b;
  HIP_CK(hipEventCreate(&a));
  HIP_CK(hipEventCreate(&b));
  HIP_CK(hipEventRecord(a, ctx.stream));
  gateDelayKernel<<<1, 1, 0, ctx.stream>>>(probeCycles);
  HIP_CK(hipEventRecord(b, ctx.stream));
  HIP_CK(hipStreamSynchronize(ctx.stream));
  float ms = 0.0f;
  HIP_CK(hipEventElapsedTime(&ms, a, b));
  HIP_CK(hipEventDestroy(a));
  HIP_CK(hipEventDestroy(b));
  if (ms <= 0.0f) ms = 1.0f;
  ctx.gateCycles = (unsigned long long)std::llround((double)probeCycles * 2.0 / (double)ms);
  if (ctx.gateCycles < 1) ctx.gateCycles = 1;
}

void emitJson(Context& ctx, const std::string& line) {
  if (ctx.rank != 0) return;
  std::fprintf(stdout, "%s\n", line.c_str());
  std::fflush(stdout);
  if (ctx.out) { std::fprintf(ctx.out, "%s\n", line.c_str()); std::fflush(ctx.out); }
}

std::string baseJson(const char* section) {
  std::ostringstream s;
  s << "\"section\":\"" << section << "\"";
  return s.str();
}

ncclDataType_t dtypeOf(const std::string& name) {
  return name == "bf16" ? ncclBfloat16 : ncclFloat32;
}
size_t dtypeSize(ncclDataType_t dtype) { return dtype == ncclBfloat16 ? 2 : 4; }
int opOf(const std::string& op) {
  if (op == "ag") return 0;
  if (op == "rs") return 1;
  if (op == "ar") return 2;
  return 3;
}
const char* opName(int op) {
  static const char* names[] = {"ag", "rs", "ar", "a2a"};
  return names[op];
}
cocclProbePlan nativePlan(const char* algo = "auto", int rawP2p = 0) {
  cocclProbePlan plan = {};
  plan.mode = 0;
  plan.depth = plan.ringSlots = 1;
  plan.interLeg.nativeAlgo = algo;
  plan.interLeg.rawP2p = rawP2p;
  plan.intraLeg.nativeAlgo = "auto";
  return plan;
}

ncclResult_t enqueue(int op, const void* send, void* recv, size_t count,
                     ncclDataType_t dtype, ncclComm_t comm, hipStream_t stream,
                     const cocclProbePlan& plan, ncclRedOp_t redOp = ncclSum) {
  cocclProbeCall call = {op, send, recv, count, dtype, redOp, comm, stream};
  return cocclProbeEnqueueWithPlan(&call, &plan);
}

ncclResult_t timeCollective(int op, const void* send, void* recv, size_t count,
                            ncclDataType_t dtype, ncclComm_t comm,
                            hipStream_t stream, const cocclProbePlan& plan,
                            int warmup, int iters, double* medianMs) {
  for (int i = 0; i < warmup; ++i) {
    ncclResult_t rc = enqueue(op, send, recv, count, dtype, comm, stream, plan);
    if (rc != ncclSuccess) return rc;
  }
  HIP_CK(hipStreamSynchronize(stream));
  std::vector<hipEvent_t> begin(iters), end(iters);
  for (int i = 0; i < iters; ++i) {
    HIP_CK(hipEventCreate(&begin[i])); HIP_CK(hipEventCreate(&end[i]));
  }
  for (int i = 0; i < iters; ++i) {
    HIP_CK(hipEventRecord(begin[i], stream));
    ncclResult_t rc = enqueue(op, send, recv, count, dtype, comm, stream, plan);
    if (rc != ncclSuccess) return rc;
    HIP_CK(hipEventRecord(end[i], stream));
  }
  HIP_CK(hipStreamSynchronize(stream));
  std::vector<double> samples(iters);
  for (int i = 0; i < iters; ++i) {
    float ms = 0; HIP_CK(hipEventElapsedTime(&ms, begin[i], end[i]));
    samples[i] = ms; HIP_CK(hipEventDestroy(begin[i])); HIP_CK(hipEventDestroy(end[i]));
  }
  *medianMs = median(std::move(samples));
  return ncclSuccess;
}

size_t collectiveCount(int op, size_t perRankBytes, ncclDataType_t dtype, int ranks) {
  const size_t elements = perRankBytes / dtypeSize(dtype);
  return (op == 1 || op == 3) ? elements / (size_t)ranks : elements;
}
size_t collectiveOutputBytes(int op, size_t perRankBytes, int ranks) {
  if (op == 0) return perRankBytes * (size_t)ranks;
  if (op == 1) return perRankBytes / (size_t)ranks;
  return perRankBytes;
}

bool loadInput(Context& ctx, const Options& opt, bool bf16, size_t bytes) {
  (void)opt;
  std::vector<uint8_t> host;
  std::string error;
  const int ok = loadRankRawPayloadFromSample(ctx.sample, ctx.rank, bf16, bytes,
                                              &host, &error) ? 1 : 0;
  int anyOk = 0;
  MPI_CK(MPI_Allreduce(&ok, &anyOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
  if (!anyOk) { if (!ok) std::fprintf(stderr, "rank %d: %s\n", ctx.rank, error.c_str()); return false; }
  HIP_CK(hipMemcpyAsync(ctx.dSend, host.data(), bytes, hipMemcpyHostToDevice, ctx.stream));
  HIP_CK(hipStreamSynchronize(ctx.stream));
  return true;
}

ncclResult_t codecCall(Context& ctx, int action, const void* input, void* output,
                       size_t count, ncclDataType_t dtype, hipStream_t stream,
                       int readEncoded, size_t scratch,
                       cocclProbeCodecResult* result) {
  cocclProbeCodecRequest req = {};
  req.compressorName = "dietgpu"; req.action = action; req.input = input;
  req.output = output; req.metadataBuf = ctx.dMeta; req.scratchBytes = scratch;
  req.count = count; req.datatype = dtype; req.stream = stream;
  req.readEncodedBytes = readEncoded;
  return cocclProbeRunCodec(ctx.world, &req, result);
}

void runCodecBasis(Context& ctx, const Options& opt) {
  const size_t sizes[] = {4ull<<20, 16ull<<20, 32ull<<20, 64ull<<20, 128ull<<20};
  for (const char* dt : {"fp32", "bf16"}) for (size_t bytes : sizes) {
    if (bytes > opt.maxBytes) continue;
    const ncclDataType_t dtype = dtypeOf(dt);
    const size_t count = bytes / dtypeSize(dtype);
    if (!loadInput(ctx, opt, dtype == ncclBfloat16, bytes)) MPI_Abort(MPI_COMM_WORLD, 2);
    cocclProbeCodecResult query = {}, first = {};
    NCCL_CK(codecCall(ctx, 0, ctx.dSend, ctx.dCodecOut, count, dtype, ctx.stream, 0, 0, &query));
    if (query.metadataBytes > 4096 || query.encodedSizeBound > ctx.capacity) {
      std::fprintf(stderr, "codec allocation too small: bound=%zu metadata=%zu\n",
                   query.encodedSizeBound, query.metadataBytes);
      MPI_Abort(MPI_COMM_WORLD, 3);
    }
    NCCL_CK(codecCall(ctx, 1, ctx.dSend, ctx.dCodecOut, count, dtype, ctx.stream, 1,
                      query.encodedSizeBound, &first));
    unsigned long long local = first.encodedBytes, sum = 0, maximum = 0;
    MPI_CK(MPI_Allreduce(&local, &sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD));
    MPI_CK(MPI_Allreduce(&local, &maximum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD));
    for (int i = 0; i < opt.warmup; ++i) {
      NCCL_CK(codecCall(ctx, 1, ctx.dSend, ctx.dCodecOut, count, dtype, ctx.stream, 0, query.encodedSizeBound, &first));
      NCCL_CK(codecCall(ctx, 2, ctx.dCodecOut, ctx.dCodecDec, count, dtype, ctx.stream, 0, query.encodedSizeBound, &first));
    }
    HIP_CK(hipStreamSynchronize(ctx.stream));
    std::vector<double> enc(opt.iters), dec(opt.iters);
    for (int i = 0; i < opt.iters; ++i) {
      hipEvent_t a, b, c;
      HIP_CK(hipEventCreate(&a)); HIP_CK(hipEventCreate(&b)); HIP_CK(hipEventCreate(&c));
      HIP_CK(hipEventRecord(a, ctx.stream));
      NCCL_CK(codecCall(ctx, 1, ctx.dSend, ctx.dCodecOut, count, dtype, ctx.stream, 0, query.encodedSizeBound, &first));
      HIP_CK(hipEventRecord(b, ctx.stream));
      NCCL_CK(codecCall(ctx, 2, ctx.dCodecOut, ctx.dCodecDec, count, dtype, ctx.stream, 0, query.encodedSizeBound, &first));
      HIP_CK(hipEventRecord(c, ctx.stream));
      HIP_CK(hipStreamSynchronize(ctx.stream));
      float x = 0, y = 0; HIP_CK(hipEventElapsedTime(&x, a, b)); HIP_CK(hipEventElapsedTime(&y, b, c));
      enc[i] = x; dec[i] = y;
      HIP_CK(hipEventDestroy(a)); HIP_CK(hipEventDestroy(b)); HIP_CK(hipEventDestroy(c));
    }
    unsigned long long bad = 0;
    if (opt.verify) {
      VerifyStats stats = {};
      verifyDeviceBuffers(ctx.dCodecDec, ctx.dSend, bytes, false,
                          (VerifyStats*)ctx.dMeta, ctx.stream, &stats);
      bad = stats.bitErrors;
    }
    const double avg = (double)sum / ctx.nRanks;
    std::ostringstream s;
    s << "{" << baseJson("codec") << ",\"dtype\":\"" << dt
      << "\",\"raw_bytes\":" << bytes << ",\"encoded_bound\":" << query.encodedSizeBound
      << ",\"l_avg\":" << avg << ",\"l_max\":" << maximum
      << ",\"ratio\":" << (double)bytes / avg << ",\"imbalance\":" << (double)maximum / avg
      << ",\"t_enc_ms\":" << median(enc) << ",\"t_dec_ms\":" << median(dec)
      << ",\"encoding\":" << first.encoding << ",\"bit_errors\":" << bad << "}";
    emitJson(ctx, s.str());
  }
}

void runHbmBasis(Context& ctx, const Options& opt) {
  const size_t bytes = 64ull << 20;
  if (bytes <= opt.maxBytes) {
    std::vector<double> samples;
    for (int i = 0; i < opt.warmup + opt.iters; ++i) {
      hipEvent_t a, b; HIP_CK(hipEventCreate(&a)); HIP_CK(hipEventCreate(&b));
      HIP_CK(hipEventRecord(a, ctx.stream));
      HIP_CK(hipMemcpyAsync(ctx.dRecv, ctx.dSend, bytes, hipMemcpyDeviceToDevice, ctx.stream));
      HIP_CK(hipEventRecord(b, ctx.stream)); HIP_CK(hipStreamSynchronize(ctx.stream));
      if (i >= opt.warmup) { float ms = 0; HIP_CK(hipEventElapsedTime(&ms, a, b)); samples.push_back(ms); }
      HIP_CK(hipEventDestroy(a)); HIP_CK(hipEventDestroy(b));
    }
    const double ms = median(std::move(samples));
    std::ostringstream s; s << "{" << baseJson("hbm_d2d_gbps") << ",\"bytes\":" << bytes
      << ",\"t_ms\":" << ms << ",\"gbps\":" << (2.0 * bytes / (ms * 1e6)) << "}";
    emitJson(ctx, s.str());
  }
}

ncclResult_t enqueueP2P(int op, const void* send, void* recv, size_t perRankBytes,
                        ncclDataType_t dtype, ncclComm_t comm, int userRank,
                        int ranks, hipStream_t stream) {
  const size_t elemBytes = dtypeSize(dtype);
  const size_t msgBytes = op == 0 ? perRankBytes : perRankBytes / (size_t)ranks;
  if (msgBytes == 0 || msgBytes % elemBytes != 0) return ncclInvalidArgument;
  const size_t msgCount = msgBytes / elemBytes;
  const char* sbase = static_cast<const char*>(send);
  char* rbase = static_cast<char*>(recv);
  ncclResult_t rc = ncclSuccess;
  ncclGroupStart();
  for (int peer = 0; peer < ranks; ++peer) {
    if (peer == userRank) continue;
    // AG sends the full per-rank payload from dSend; RS sends that peer's chunk.
    const size_t soff = op == 0 ? 0 : (size_t)peer * msgBytes;
    const size_t roff = (size_t)peer * msgBytes;
    if (rc == ncclSuccess)
      rc = ncclSend(sbase + soff, msgCount, dtype, peer, comm, stream);
    if (rc == ncclSuccess)
      rc = ncclRecv(rbase + roff, msgCount, dtype, peer, comm, stream);
  }
  const ncclResult_t endRc = ncclGroupEnd();
  return rc != ncclSuccess ? rc : endRc;
}

ncclResult_t timeP2P(int op, const void* send, void* recv, size_t perRankBytes,
                     ncclDataType_t dtype, ncclComm_t comm, hipStream_t stream,
                     int warmup, int iters, double* medianMs) {
  int ranks = 0, userRank = 0;
  NCCL_CK(ncclCommCount(comm, &ranks));
  NCCL_CK(ncclCommUserRank(comm, &userRank));
  for (int i = 0; i < warmup; ++i) {
    ncclResult_t rc = enqueueP2P(op, send, recv, perRankBytes, dtype, comm,
                                 userRank, ranks, stream);
    if (rc != ncclSuccess) return rc;
  }
  HIP_CK(hipStreamSynchronize(stream));
  std::vector<hipEvent_t> begin(iters), end(iters);
  for (int i = 0; i < iters; ++i) {
    HIP_CK(hipEventCreate(&begin[i]));
    HIP_CK(hipEventCreate(&end[i]));
  }
  for (int i = 0; i < iters; ++i) {
    HIP_CK(hipEventRecord(begin[i], stream));
    ncclResult_t rc = enqueueP2P(op, send, recv, perRankBytes, dtype, comm,
                                 userRank, ranks, stream);
    if (rc != ncclSuccess) return rc;
    HIP_CK(hipEventRecord(end[i], stream));
  }
  HIP_CK(hipStreamSynchronize(stream));
  std::vector<double> samples(iters);
  for (int i = 0; i < iters; ++i) {
    float ms = 0;
    HIP_CK(hipEventElapsedTime(&ms, begin[i], end[i]));
    samples[i] = ms;
    HIP_CK(hipEventDestroy(begin[i]));
    HIP_CK(hipEventDestroy(end[i]));
  }
  *medianMs = median(std::move(samples));
  return ncclSuccess;
}

void runNativeSet(Context& ctx, const Options& opt, const char* section,
                  ncclComm_t comm, const char* dt, bool worldScope) {
  int ranks = 0; NCCL_CK(ncclCommCount(comm, &ranks));
  const size_t localSizes[] = {1ull<<20, 4ull<<20, 16ull<<20, 64ull<<20};
  const size_t globalSizes[] = {4ull<<20, 16ull<<20, 64ull<<20, 128ull<<20};
  const size_t* sizes = worldScope ? globalSizes : localSizes;
  for (int k = 0; k < 4; ++k) {
    const size_t bytes = sizes[k];
    if (bytes > opt.maxBytes || bytes % (dtypeSize(dtypeOf(dt)) * (size_t)ranks) != 0) continue;
    if (!loadInput(ctx, opt, std::string(dt) == "bf16", bytes)) MPI_Abort(MPI_COMM_WORLD, 2);
    for (int item = 0; item < 7; ++item) {
      if (worldScope && item == 1) continue;  // world AG is reported once.
      if (worldScope && item == 3) continue;  // world RS is reported once.
      const int op = item < 2 ? 0 : item < 4 ? 1 : item < 6 ? 2 : 3;
      const char* names[] = {"ag_ring", "ag_p2p", "rs_ring", "rs_p2p", "ar_ring", "ar_tree", "a2a"};
      cocclProbePlan plan = nativePlan(item == 5 ? "tree" : "ring", 0);
      const size_t count = collectiveCount(op, bytes, dtypeOf(dt), ranks);
      double ms = 0;
      if (item == 1 || item == 3) {
        // Explicit grouped ncclSend/ncclRecv exchange (not the rawP2p backend
        // path, which repeated native ring).
        NCCL_CK(timeP2P(op, ctx.dSend, ctx.dRecv, bytes, dtypeOf(dt), comm,
                        ctx.stream, opt.warmup, opt.iters, &ms));
      } else {
        NCCL_CK(timeCollective(op, ctx.dSend, ctx.dRecv, count, dtypeOf(dt), comm,
                               ctx.stream, plan, opt.warmup, opt.iters, &ms));
      }
      std::ostringstream s;
      s << "{" << baseJson(section) << ",\"name\":\"" << (worldScope ? opName(op) : names[item])
        << "\",\"dtype\":\"" << dt << "\",\"comm_ranks\":" << ranks
        << ",\"per_rank_input_bytes\":" << bytes << ",\"count\":" << count
        << ",\"t_ms\":" << ms << "}";
      emitJson(ctx, s.str());
    }
  }
}

void runWorldBasis(Context& ctx, const Options& opt) {
  for (const char* dt : {"bf16", "fp32"}) {
    int ranks = 0; NCCL_CK(ncclCommCount(ctx.world, &ranks));
    const size_t sizes[] = {4ull<<20, 16ull<<20, 64ull<<20, 128ull<<20};
    for (size_t bytes : sizes) {
      if (bytes > opt.maxBytes || bytes % (dtypeSize(dtypeOf(dt)) * (size_t)ranks) != 0) continue;
      if (!loadInput(ctx, opt, std::string(dt) == "bf16", bytes)) MPI_Abort(MPI_COMM_WORLD, 2);
      const char* names[] = {"ag", "rs", "ar_ring", "ar_tree", "a2a"};
      const int ops[] = {0, 1, 2, 2, 3};
      for (int i = 0; i < 5; ++i) {
        cocclProbePlan plan = nativePlan(i == 3 ? "tree" : "ring", 0);
        const size_t count = collectiveCount(ops[i], bytes, dtypeOf(dt), ranks);
        double ms = 0;
        NCCL_CK(timeCollective(ops[i], ctx.dSend, ctx.dRecv, count, dtypeOf(dt), ctx.world,
                               ctx.stream, plan, opt.warmup, opt.iters, &ms));
        std::ostringstream s;
        s << "{" << baseJson("native_world") << ",\"name\":\"" << names[i]
          << "\",\"dtype\":\"" << dt << "\",\"comm_ranks\":" << ranks
          << ",\"per_rank_input_bytes\":" << bytes << ",\"count\":" << count
          << ",\"t_ms\":" << ms << "}";
        emitJson(ctx, s.str());
      }
    }
  }
}

double syncSmall(Context& ctx, bool allgather) {
  std::vector<double> samples;
  uint64_t host64 = 0;
  uint8_t hostBytes[256];
  for (int i = 0; i < 22; ++i) {
    hipEvent_t a, b; HIP_CK(hipEventCreate(&a)); HIP_CK(hipEventCreate(&b));
    HIP_CK(hipEventRecord(a, ctx.stream));
    cocclProbePlan plan = nativePlan();
    if (allgather) NCCL_CK(enqueue(0, ctx.dSend, ctx.dRecv, 256, ncclInt8, ctx.world, ctx.stream, plan));
    else NCCL_CK(enqueue(2, ctx.dSend, ctx.dRecv, 1, ncclUint64, ctx.world, ctx.stream, plan, ncclMax));
    HIP_CK(hipMemcpyAsync(allgather ? (void*)hostBytes : (void*)&host64, ctx.dRecv,
                          allgather ? 256 : 8, hipMemcpyDeviceToHost, ctx.stream));
    HIP_CK(hipEventRecord(b, ctx.stream)); HIP_CK(hipStreamSynchronize(ctx.stream));
    if (i >= 2) { float ms = 0; HIP_CK(hipEventElapsedTime(&ms, a, b)); samples.push_back(ms); }
    HIP_CK(hipEventDestroy(a)); HIP_CK(hipEventDestroy(b));
  }
  return median(std::move(samples));
}

double soloCodec(Context& ctx, size_t bytes, int cycles, int iterations,
                 const cocclProbeCodecResult& q) {
  const size_t count = bytes / 2;
  cocclProbeCodecResult r = {};
  std::vector<double> samples;
  for (int i = 0; i < 2 + iterations; ++i) {
    hipEvent_t a, b; HIP_CK(hipEventCreate(&a)); HIP_CK(hipEventCreate(&b));
    HIP_CK(hipEventRecord(a, ctx.codecStream));
    for (int c = 0; c < cycles; ++c) {
      NCCL_CK(codecCall(ctx, 1, ctx.dSend, ctx.dCodecOut, count, ncclBfloat16,
                        ctx.codecStream, 0, q.encodedSizeBound, &r));
      NCCL_CK(codecCall(ctx, 2, ctx.dCodecOut, ctx.dCodecDec, count, ncclBfloat16,
                        ctx.codecStream, 0, q.encodedSizeBound, &r));
    }
    HIP_CK(hipEventRecord(b, ctx.codecStream)); HIP_CK(hipStreamSynchronize(ctx.codecStream));
    if (i >= 2) { float ms = 0; HIP_CK(hipEventElapsedTime(&ms, a, b)); samples.push_back(ms); }
    HIP_CK(hipEventDestroy(a)); HIP_CK(hipEventDestroy(b));
  }
  return median(std::move(samples));
}

double soloComm(Context& ctx, ncclComm_t comm, size_t bytes, int iterations) {
  int ranks = 0; NCCL_CK(ncclCommCount(comm, &ranks));
  cocclProbePlan plan = nativePlan("ring");
  double ms = 0;
  NCCL_CK(timeCollective(0, ctx.dSend, ctx.dRecv, bytes / 2, ncclBfloat16,
                         comm, ctx.commStream, plan, 2, iterations, &ms));
  return ms;
}

void contention(Context& ctx, const char* name, ncclComm_t comm, size_t bytes) {
  const size_t count = bytes / 2;
  cocclProbeCodecResult q = {}, r = {};
  NCCL_CK(codecCall(ctx, 0, ctx.dSend, ctx.dCodecOut, count, ncclBfloat16,
                    ctx.codecStream, 0, 0, &q));
  // Single codec cycle and single solo comm to pick a balanced repeat count k.
  const double t_codec_1_ms = soloCodec(ctx, bytes, 1, 6, q);
  const double t_comm_solo_ms = soloComm(ctx, comm, bytes, 10);
  int k = (int)std::llround(t_comm_solo_ms / std::max(t_codec_1_ms, 1e-6));
  k = std::max(1, std::min(16, k));
  const double t_codec_solo_ms = soloCodec(ctx, bytes, k, 6, q);
  cocclProbePlan plan = nativePlan("ring");
  const int warmup = 2, iters = 10;
  std::vector<double> codecConc, commConc, bothSamples, startSkews, overlapRatios;
  codecConc.reserve(iters); commConc.reserve(iters); bothSamples.reserve(iters);
  startSkews.reserve(iters); overlapRatios.reserve(iters);
  hipEvent_t gate, cBeg, cEnd, mBeg, mEnd;
  HIP_CK(hipEventCreate(&gate)); HIP_CK(hipEventCreate(&cBeg));
  HIP_CK(hipEventCreate(&cEnd)); HIP_CK(hipEventCreate(&mBeg));
  HIP_CK(hipEventCreate(&mEnd));
  for (int i = 0; i < warmup + iters; ++i) {
    HIP_CK(hipStreamSynchronize(ctx.codecStream));
    HIP_CK(hipStreamSynchronize(ctx.commStream));
    HIP_CK(hipStreamSynchronize(ctx.stream));
    MPI_CK(MPI_Barrier(MPI_COMM_WORLD));
    // GPU starting gun: both streams wait on `gate`, then each records its own
    // start event right after the gun so CPU dispatch latency is excluded.
    gateDelayKernel<<<1, 1, 0, ctx.stream>>>(ctx.gateCycles);
    HIP_CK(hipEventRecord(gate, ctx.stream));
    HIP_CK(hipStreamWaitEvent(ctx.commStream, gate, 0));
    HIP_CK(hipEventRecord(mBeg, ctx.commStream));
    NCCL_CK(enqueue(0, ctx.dSend, ctx.dRecv, count, ncclBfloat16, comm,
                    ctx.commStream, plan));
    HIP_CK(hipEventRecord(mEnd, ctx.commStream));
    HIP_CK(hipStreamWaitEvent(ctx.codecStream, gate, 0));
    HIP_CK(hipEventRecord(cBeg, ctx.codecStream));
    for (int c = 0; c < k; ++c) {
      NCCL_CK(codecCall(ctx, 1, ctx.dSend, ctx.dCodecOut, count, ncclBfloat16,
                        ctx.codecStream, 0, q.encodedSizeBound, &r));
      NCCL_CK(codecCall(ctx, 2, ctx.dCodecOut, ctx.dCodecDec, count, ncclBfloat16,
                        ctx.codecStream, 0, q.encodedSizeBound, &r));
    }
    HIP_CK(hipEventRecord(cEnd, ctx.codecStream));
    HIP_CK(hipStreamSynchronize(ctx.codecStream));
    HIP_CK(hipStreamSynchronize(ctx.commStream));
    if (i >= warmup) {
      float m0 = 0, m1 = 0, c0 = 0, c1 = 0;
      HIP_CK(hipEventElapsedTime(&m0, gate, mBeg));
      HIP_CK(hipEventElapsedTime(&m1, gate, mEnd));
      HIP_CK(hipEventElapsedTime(&c0, gate, cBeg));
      HIP_CK(hipEventElapsedTime(&c1, gate, cEnd));
      const double commConcMs = m1 - m0;
      const double codecConcMs = c1 - c0;
      const double overlapMs = std::max(0.0, std::min((double)m1, (double)c1) -
                                                 std::max((double)m0, (double)c0));
      const double bothMs = (double)std::max(m1, c1) - (double)std::min(m0, c0);
      codecConc.push_back(codecConcMs);
      commConc.push_back(commConcMs);
      bothSamples.push_back(bothMs);
      startSkews.push_back(std::fabs((double)m0 - (double)c0));
      overlapRatios.push_back(overlapMs / std::max(commConcMs, 1e-9));
    }
  }
  HIP_CK(hipEventDestroy(gate)); HIP_CK(hipEventDestroy(cBeg));
  HIP_CK(hipEventDestroy(cEnd)); HIP_CK(hipEventDestroy(mBeg));
  HIP_CK(hipEventDestroy(mEnd));
  const double t_codec_conc_ms = median(codecConc);
  const double t_comm_conc_ms = median(commConc);
  const double t_both_ms = median(bothSamples);
  const double codec_min_ms = minOf(codecConc);
  const double codec_p90_ms = p90Of(codecConc);
  const double comm_min_ms = minOf(commConc);
  const double comm_p90_ms = p90Of(commConc);
  const double start_skew_ms = median(startSkews);
  const double overlap_ratio = median(overlapRatios);
  const double rho_codec = t_codec_solo_ms / std::max(t_codec_conc_ms, 1e-9);
  const double rho_comm = t_comm_solo_ms / std::max(t_comm_conc_ms, 1e-9);
  const double rho_overall =
      std::max(t_codec_solo_ms, t_comm_solo_ms) / std::max(t_both_ms, 1e-9);
  std::ostringstream s; s << "{" << baseJson(name) << ",\"bytes\":" << bytes
    << ",\"k_cycles\":" << k
    << ",\"t_codec_1_ms\":" << t_codec_1_ms
    << ",\"t_codec_solo_ms\":" << t_codec_solo_ms
    << ",\"t_codec_conc_ms\":" << t_codec_conc_ms
    << ",\"codec_min_ms\":" << codec_min_ms
    << ",\"codec_p90_ms\":" << codec_p90_ms
    << ",\"rho_codec\":" << rho_codec
    << ",\"t_comm_solo_ms\":" << t_comm_solo_ms
    << ",\"t_comm_conc_ms\":" << t_comm_conc_ms
    << ",\"comm_min_ms\":" << comm_min_ms
    << ",\"comm_p90_ms\":" << comm_p90_ms
    << ",\"rho_comm\":" << rho_comm
    << ",\"t_both_ms\":" << t_both_ms
    << ",\"rho_overall\":" << rho_overall
    << ",\"start_skew_ms\":" << start_skew_ms
    << ",\"overlap_ratio\":" << overlap_ratio << "}";
  emitJson(ctx, s.str());
}

void runDeltaBasis(Context& ctx) {
  { std::ostringstream s; s << "{" << baseJson("sync_and_contention") << ",\"name\":\"delta_lmax_ms\",\"value\":" << syncSmall(ctx, false) << "}"; emitJson(ctx, s.str()); }
  { std::ostringstream s; s << "{" << baseJson("sync_and_contention") << ",\"name\":\"delta_meta_ms\",\"value\":" << syncSmall(ctx, true) << "}"; emitJson(ctx, s.str()); }
}

void runRhoBasis(Context& ctx, const Options& opt) {
  const size_t bytes = 32ull << 20;
  if (bytes <= opt.maxBytes && loadInput(ctx, opt, true, bytes)) {
    contention(ctx, "rho_intra", ctx.sub.intraComm, bytes);
    if (ctx.sub.nNodes > 1) contention(ctx, "rho_inter", ctx.sub.interComm, bytes);
  }
}

const char* compPtr(const std::string& value) {
  return value.empty() || value == "none" || value == "raw" ? nullptr : value.c_str();
}

int broadcastPlanLine(Context& ctx, FILE* input, std::string* line) {
  uint64_t length = 0;
  if (ctx.rank == 0) {
    std::string value;
    int c = 0;
    while ((c = std::fgetc(input)) != EOF) {
      if (c == '\n') break;
      value += (char)c;
    }
    if (!value.empty() && value.back() == '\r') value.pop_back();
    if (!value.empty() || c != EOF) length = value.size() + 1;
    if (length) *line = value;
  }
  MPI_CK(MPI_Bcast(&length, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD));
  if (!length) return 0;
  line->resize((size_t)length);
  MPI_CK(MPI_Bcast(&(*line)[0], (int)length, MPI_BYTE, 0, MPI_COMM_WORLD));
  line->resize((size_t)length - 1);
  return 1;
}

void runBatch(Context& ctx, const Options& opt) {
  FILE* input = nullptr;
  if (ctx.rank == 0) {
    input = opt.planFile == "-" ? stdin : std::fopen(opt.planFile.c_str(), "r");
    if (!input) { std::perror(opt.planFile.c_str()); MPI_Abort(MPI_COMM_WORLD, 2); }
  }
  std::string line;
  long long lineNumber = 0;
  while (broadcastPlanLine(ctx, input, &line)) {
    ++lineNumber;
    if (line.empty() || line[0] == '#') continue;
    const std::string id = jsonString(line, "id", std::to_string(lineNumber));
    const std::string opText = jsonString(line, "op", "ag");
    const std::string dt = jsonString(line, "dtype", "bf16");
    const std::string modeText = jsonString(line, "mode", "native");
    const int op = opOf(opText), mode = modeText == "oneshot" ? 1 : modeText == "twoshot" ? 2 : 0;
    const ncclDataType_t dtype = dtypeOf(dt);
    const size_t bytes = jsonSize(line, "bytes", 0);
    const int verify = (int)jsonInt(line, "verify", opt.verify);
    int rc = ncclSuccess;
    if (bytes == 0 || bytes > opt.maxBytes || bytes % dtypeSize(dtype) != 0 ||
        ((op == 1 || op == 3) && bytes % (dtypeSize(dtype) * (size_t)ctx.nRanks) != 0) ||
        collectiveOutputBytes(op, bytes, ctx.nRanks) > ctx.capacity) rc = ncclInvalidArgument;
    if (rc == ncclSuccess && !loadInput(ctx, opt, dtype == ncclBfloat16, bytes)) rc = ncclInvalidUsage;
    NCCL_CK(cocclProbeResetPlanCaches(ctx.world));
    HIP_CK(hipDeviceSynchronize());
    MPI_CK(MPI_Barrier(MPI_COMM_WORLD));
    const size_t count = bytes ? collectiveCount(op, bytes, dtype, ctx.nRanks) : 0;
    cocclProbePlan plan = {};
    plan.mode = mode; plan.depth = (int)jsonInt(line, "depth", 1);
    plan.ringSlots = (int)jsonInt(line, "ring_slots", 1);
    plan.sliceBytes = jsonSize(line, "slice_bytes", 0);
    const std::string interComp = jsonString(line, "inter_comp", "none");
    const std::string intraComp = jsonString(line, "intra_comp", "none");
    const std::string interAlgo = jsonString(line, "inter_algo", "auto");
    const std::string intraAlgo = jsonString(line, "intra_algo", "auto");
    const std::string interTransport = jsonString(line, "inter_transport", "auto");
    const std::string intraTransport = jsonString(line, "intra_transport", "auto");
    plan.interLeg = {compPtr(interComp), interAlgo.c_str(), interTransport.c_str(),
        (int)jsonInt(line, "inter_raw_p2p", 0), jsonDouble(line, "breaker", 0.98)};
    plan.intraLeg = {compPtr(intraComp), intraAlgo.c_str(), intraTransport.c_str(),
        (int)jsonInt(line, "intra_raw_p2p", 0), jsonDouble(line, "breaker", 0.98)};
    if (rc == ncclSuccess && verify) {
      // Native ring/tree reductions have different floating-point association;
      // verify each against itself rather than against an unrelated auto plan.
      cocclProbePlan reference = mode == 0 ? plan : nativePlan();
      rc = enqueue(op, ctx.dSend, ctx.dRef, count, dtype, ctx.world, ctx.stream, reference);
      if (rc == ncclSuccess) HIP_CK(hipStreamSynchronize(ctx.stream));
    }
    double ms = 0;
    if (rc == ncclSuccess) rc = timeCollective(op, ctx.dSend, ctx.dRecv, count, dtype,
        ctx.world, ctx.stream, plan, opt.warmup, opt.iters, &ms);
    unsigned long long bitErrors = 0;
    double maxRel = 0.0;
    if (rc == ncclSuccess && verify) {
      VerifyStats stats = {};
      verifyDeviceBuffers(ctx.dRecv, ctx.dRef, collectiveOutputBytes(op, bytes, ctx.nRanks),
                          dtype == ncclFloat32 && (op == 1 || op == 2),
                          (VerifyStats*)ctx.dMeta, ctx.stream, &stats);
      bitErrors = stats.bitErrors; maxRel = verifyMaxRel(stats);
    }
    if (ctx.rank == 0) {
      std::ostringstream s;
      s << "{\"id\":\"" << jsonEscape(id) << "\",\"op\":\"" << opText << "\",\"dtype\":\"" << dt
        << "\",\"mode\":\"" << modeText << "\",\"per_rank_input_bytes\":" << bytes
        << ",\"count\":" << count << ",\"rc\":" << rc << ",\"med_ms\":" << ms
        << ",\"bit_errors\":" << bitErrors << ",\"max_rel_err\":" << maxRel << "}";
      emitJson(ctx, s.str());
    }
  }
  if (ctx.rank == 0 && input != stdin) std::fclose(input);
}

Options parseOptions(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (arg == "--mode") opt.mode = next();
    else if (arg == "--basis-scope") opt.basisScope = next();
    else if (arg == "--grad-file") opt.gradFile = next();
    else if (arg == "--plan-file") opt.planFile = next();
    else if (arg == "--out") opt.outFile = next();
    else if (arg == "--warmup") opt.warmup = std::max(0, std::atoi(next()));
    else if (arg == "--iters") opt.iters = std::max(1, std::atoi(next()));
    else if (arg == "--max-bytes") opt.maxBytes = parseSize(next());
    else if (arg == "--verify") opt.verify = std::atoi(next()) != 0;
    else { std::fprintf(stderr, "unknown option: %s\n", arg.c_str()); MPI_Abort(MPI_COMM_WORLD, 2); }
  }
  if (opt.mode != "basis" && opt.mode != "batch") MPI_Abort(MPI_COMM_WORLD, 2);
  if (opt.basisScope != "all" && opt.basisScope != "hw" && opt.basisScope != "plugin")
    MPI_Abort(MPI_COMM_WORLD, 2);
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_CK(MPI_Init(&argc, &argv));
  const auto runWallBegin = std::chrono::steady_clock::now();
  Context ctx;
  MPI_CK(MPI_Comm_rank(MPI_COMM_WORLD, &ctx.rank));
  MPI_CK(MPI_Comm_size(MPI_COMM_WORLD, &ctx.nRanks));
  const Options opt = parseOptions(argc, argv);
  MPI_Comm local;
  MPI_CK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local));
  MPI_CK(MPI_Comm_rank(local, &ctx.localRank));
  int devices = 0; HIP_CK(hipGetDeviceCount(&devices));
  if (devices <= 0) MPI_Abort(MPI_COMM_WORLD, 2);
  ctx.device = ctx.localRank % devices; HIP_CK(hipSetDevice(ctx.device));
  ncclUniqueId id;
  if (ctx.rank == 0) NCCL_CK(ncclGetUniqueId(&id));
  MPI_CK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
  NCCL_CK(ncclCommInitRank(&ctx.world, ctx.nRanks, id, ctx.rank));
  NCCL_CK(cocclProbeGetSubComms(ctx.world, &ctx.sub));
  int leastPrio = 0, greatestPrio = 0;
  HIP_CK(hipDeviceGetStreamPriorityRange(&leastPrio, &greatestPrio));
  HIP_CK(hipStreamCreateWithFlags(&ctx.stream, hipStreamNonBlocking));
  HIP_CK(hipStreamCreateWithPriority(&ctx.codecStream, hipStreamNonBlocking, leastPrio));
  HIP_CK(hipStreamCreateWithPriority(&ctx.commStream, hipStreamNonBlocking, greatestPrio));
  calibrateGate(ctx);
  ctx.capacity = opt.maxBytes * (size_t)ctx.nRanks;
  for (void** p : {&ctx.dSend, &ctx.dRecv, &ctx.dRef, &ctx.dCodecOut, &ctx.dCodecDec})
    HIP_CK(hipMalloc(p, ctx.capacity));
  HIP_CK(hipMalloc(&ctx.dMeta, 4096));
  if (ctx.rank == 0 && !opt.outFile.empty()) {
    ctx.out = std::fopen(opt.outFile.c_str(), "w");
    if (!ctx.out) { std::perror(opt.outFile.c_str()); MPI_Abort(MPI_COMM_WORLD, 2); }
  }
  ctx.sample = resolveProbeSample(opt.gradFile);
  if (ctx.rank == 0) {
    std::ostringstream s;
    s << "{" << baseJson("sample_info") << ",\"source\":\""
      << jsonEscape(ctx.sample.source) << "\",\"path\":\""
      << jsonEscape(ctx.sample.path) << "\",\"file_bytes\":"
      << ctx.sample.fileBytes << "}";
    emitJson(ctx, s.str());
  }
  if (opt.mode == "basis") {
    if (opt.basisScope == "plugin") {
      runCodecBasis(ctx, opt);
      runRhoBasis(ctx, opt);
    } else {
      if (opt.basisScope == "all") runCodecBasis(ctx, opt);
      runHbmBasis(ctx, opt);
      runNativeSet(ctx, opt, "intra", ctx.sub.intraComm, "bf16", false);
      if (ctx.sub.nNodes > 1) runNativeSet(ctx, opt, "inter", ctx.sub.interComm, "bf16", false);
      runWorldBasis(ctx, opt);
      runDeltaBasis(ctx);
      if (opt.basisScope == "all") runRhoBasis(ctx, opt);
    }
  } else {
    runBatch(ctx, opt);
  }
  HIP_CK(hipDeviceSynchronize());
  { std::ostringstream s; s << "{" << baseJson("run_wall")
      << ",\"mode\":\"" << opt.mode << "\",\"ms\":"
      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - runWallBegin).count()
      << "}"; emitJson(ctx, s.str()); }
  for (void* p : {ctx.dSend, ctx.dRecv, ctx.dRef, ctx.dCodecOut, ctx.dCodecDec, ctx.dMeta}) HIP_CK(hipFree(p));
  HIP_CK(hipStreamDestroy(ctx.stream)); HIP_CK(hipStreamDestroy(ctx.codecStream)); HIP_CK(hipStreamDestroy(ctx.commStream));
  NCCL_CK(ncclCommDestroy(ctx.world));
  if (ctx.out) std::fclose(ctx.out);
  MPI_CK(MPI_Comm_free(&local));
  MPI_CK(MPI_Finalize());
  return 0;
}
