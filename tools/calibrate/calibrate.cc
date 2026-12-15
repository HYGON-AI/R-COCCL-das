// calibrate.c - lightweight throughput/correctness sweep for COCCL configs.
//
// This is a standalone user program: it links librccl through the public nccl
// API and adds nothing to the library. One process group (one mpirun) runs one
// config variant, because COCCL reads COCCL_CONFIG_FILE once per process
// (cocclConfigInitialize is process-local and immutable). Within that process
// it sweeps every requested primitive x size, so the per-launch cost is paid
// once per variant, not once per cell.
//
// Usage (rank 0 prints CSV rows to stdout):
//   mpirun ... ./calibrate --variant native \
//       --primitives allgather,reducescatter,alltoall,allreduce \
//       --sizes 8M,32M,128M --warmup 3 --iters 10 [--bitwise] [--check 1]
//
// --compressor labels the codec in the CSV when the variant name is not the
// compressor (algorithm variants); it does not change library behaviour.
//
// Sizes are bytes per rank: AllGather input, ReduceScatter output, AllToAll
// per-peer, AllReduce total. The runner converts thresholds with the rank
// count; see scripts/calibrate.sh and tools/calibrate/analyze.py.
//
// Correctness: input is a deterministic hash-based pattern (float, gradient-
// like magnitude) that both host and device can reproduce at any index, so it
// can be checked on a sample without copying the full buffers. Lossless codecs
// should pass --bitwise; lossy codecs use relative error.

#include <mpi.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SIZES 32
#define MAX_ITERS 128
#define SAMPLES 1024

enum { P_AG, P_RS, P_A2A, P_AR, P_COUNT };
static const char* kPrimName[P_COUNT] = {
    "allgather", "reducescatter", "alltoall", "allreduce"};

// Deterministic value at (rank, index). Stateless, so the host can recompute
// any sampled element without replaying the stream. Magnitude ~[-0.64, 0.64)
// resembles gradient data: compressible enough to be representative, and the
// reduce sums stay comfortably inside float range.
__host__ __device__ static inline uint32_t mix32(uint32_t x) {
  x += 0x9e3779b9u;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__host__ __device__ static inline float fillValue(int rank, size_t i) {
  uint32_t b = mix32(mix32((uint32_t)rank + 0x12345u) ^ (uint32_t)i);
  return (float)((int32_t)b) * 3.0e-10f;
}

__global__ void fillKernel(float* p, size_t n, int rank) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) p[i] = fillValue(rank, i);
  return;
}

__global__ void sampleKernel(const float* src, const unsigned long long* idx,
                             float* out, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = src[idx[t]];
  return;
}

static void die(const char* msg) {
  fprintf(stderr, "calibrate: %s\n", msg);
  MPI_Abort(MPI_COMM_WORLD, 1);
  return;
}

static size_t parseSize(const char* s) {
  char* end = NULL;
  double v = strtod(s, &end);
  if (end == s) die("bad size");
  size_t mul = 1;
  if (*end == 'k' || *end == 'K') mul = 1024ull;
  else if (*end == 'm' || *end == 'M') mul = 1024ull * 1024;
  else if (*end == 'g' || *end == 'G') mul = 1024ull * 1024 * 1024;
  else if (*end != '\0') die("bad size suffix");
  return (size_t)(v * (double)mul);
}

static int parseList(const char* s, size_t* out, int max) {
  int n = 0;
  char* copy = strdup(s);
  if (!copy) die("oom");
  for (char* tok = strtok(copy, ", "); tok; tok = strtok(NULL, ", ")) {
    if (n >= max) die("too many sizes");
    out[n++] = parseSize(tok);
  }
  free(copy);
  return n;
}

static int parsePrims(const char* s) {
  int mask = 0;
  char* copy = strdup(s);
  if (!copy) die("oom");
  for (char* tok = strtok(copy, ", "); tok; tok = strtok(NULL, ", ")) {
    int hit = -1;
    for (int p = 0; p < P_COUNT; ++p)
      if (strcmp(tok, kPrimName[p]) == 0) hit = p;
    if (hit < 0) die("unknown primitive");
    mask |= 1 << hit;
  }
  free(copy);
  return mask;
}

// Buffer bytes per rank for a primitive at the given per-rank size.
// inBytes/outBytes: the actual nccl buffer sizes (both scale with nranks for
// the collectives whose wire volume is size*nranks).
static void bufferBytes(int prim, size_t size, int nranks, size_t* inBytes,
                        size_t* outBytes, size_t* movedBytes) {
  switch (prim) {
    case P_AG:
      *inBytes = size;
      *outBytes = size * (size_t)nranks;
      *movedBytes = size * (size_t)(nranks + 1);
      break;
    case P_RS:
      *inBytes = size * (size_t)nranks;
      *outBytes = size;
      *movedBytes = size * (size_t)(nranks + 1);
      break;
    case P_A2A:
      *inBytes = size * (size_t)nranks;
      *outBytes = size * (size_t)nranks;
      *movedBytes = 2 * size * (size_t)nranks;
      break;
    default:  // P_AR
      *inBytes = size;
      *outBytes = size;
      *movedBytes = 2 * size;
      break;
  }
  return;
}

static float expected(int prim, int rank, int nranks, size_t sizePerRank,
                      size_t outIndex) {
  size_t count = sizePerRank / sizeof(float);
  switch (prim) {
    case P_AG: {
      // Output block r is rank r's input buffer.
      int owner = (int)(outIndex / count);
      return fillValue(owner, outIndex % count);
    }
    case P_A2A: {
      // Receive block r comes from rank r, which sent the block addressed to
      // this rank; element j of that block is send index rank*count + j.
      int src = (int)(outIndex / count);
      size_t j = outIndex % count;
      return fillValue(src, (size_t)rank * count + j);
    }
    case P_RS: {
      // ReduceScatter delivers block `rank` (reduced across all ranks) to
      // this rank: recv[i] = sum_r send_r[rank*count + i].
      double sum = 0.0;
      for (int r = 0; r < nranks; ++r)
        sum += (double)fillValue(r, (size_t)rank * count + outIndex);
      return (float)sum;
    }
    default: {  // P_AR
      double sum = 0.0;
      for (int r = 0; r < nranks; ++r) sum += (double)fillValue(r, outIndex);
      return (float)sum;
    }
  }
}

static int runCheck(int prim, const float* devOut, int rank, int nranks,
                    size_t sizePerRank, float tol, int bitwise, double* errMax,
                    int* bitErrs, hipStream_t stream, float* devSamples,
                    unsigned long long* devIdx, float* hostSamples) {
  size_t count = sizePerRank / sizeof(float);
  size_t outElems = (prim == P_AG || prim == P_A2A) ? count * (size_t)nranks
                                                   : count;
  unsigned long long* idx = (unsigned long long*)calloc(SAMPLES, sizeof(*idx));
  if (!idx) die("oom");
  uint32_t s = 0x51ed270bu ^ (uint32_t)(rank * 2654435761u);
  for (int i = 0; i < SAMPLES; ++i) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    idx[i] = (unsigned long long)(s % outElems);
  }
  hipMemcpyAsync(devIdx, idx, SAMPLES * sizeof(*idx), hipMemcpyHostToDevice,
                 stream);
  sampleKernel<<<(SAMPLES + 127) / 128, 128, 0, stream>>>(devOut, devIdx,
                                                          devSamples, SAMPLES);
  hipMemcpyAsync(hostSamples, devSamples, SAMPLES * sizeof(float),
                 hipMemcpyDeviceToHost, stream);
  hipStreamSynchronize(stream);
  int badBit = 0, badFinite = 0;
  double maxErr = 0.0;
  for (int i = 0; i < SAMPLES; ++i) {
    float got = hostSamples[i];
    float want = expected(prim, rank, nranks, sizePerRank, idx[i]);
    if (!isfinite(got)) {
      ++badFinite;
      continue;
    }
    double d = (double)got - (double)want;
    double a = d < 0 ? -d : d;
    double rel = a / ((double)(want < 0 ? -want : want) + 1e-30);
    if (rel > maxErr) maxErr = rel;
    // Only the pure data-movement collectives can be checked bit-exactly:
    // reductions depend on fp summation order even with a lossless codec.
    if (bitwise && (prim == P_AG || prim == P_A2A)) {
      uint32_t g, w;
      memcpy(&g, &got, 4);
      memcpy(&w, &want, 4);
      if (g != w) ++badBit;
    }
    if (!bitwise && a > 1e-30 && rel > tol) ++badBit;  // tol violations for lossy
  }
  free(idx);
  *errMax = maxErr;
  *bitErrs = badBit;
  if (badFinite > 0) return 0;
  if (bitwise && (prim == P_AG || prim == P_A2A)) return badBit == 0;
  return badBit == 0;
}

static void runPrim(int prim, int rank, int nranks, ncclComm_t comm,
                    const size_t* sizes, int nsizes, int warmup, int iters,
                    const char* variant, const char* compressor, int doCheck,
                    int bitwise, float tol, hipStream_t stream, float* dIn,
                    float* dOut, size_t capIn, size_t capOut,
                    const size_t* checkSizes, int ncheck) {
  (void)capIn;
  (void)capOut;
  float* devSamples = NULL;
  unsigned long long* devIdx = NULL;
  float* hostSamples = (float*)malloc(SAMPLES * sizeof(float));
  hipMalloc((void**)&devSamples, SAMPLES * sizeof(float));
  hipMalloc((void**)&devIdx, SAMPLES * sizeof(unsigned long long));
  if (!hostSamples) die("oom");
  hipEvent_t ev[MAX_ITERS + 1];
  for (int i = 0; i <= MAX_ITERS; ++i) hipEventCreate(&ev[i]);

  for (int si = 0; si < nsizes; ++si) {
    size_t size = sizes[si];
    size_t inBytes, outBytes, movedBytes;
    bufferBytes(prim, size, nranks, &inBytes, &outBytes, &movedBytes);
    size_t count = size / sizeof(float);
    size_t grid = (count + 255) / 256;
    if (grid > 4096) grid = 4096;
    fillKernel<<<grid, 256, 0, stream>>>(dIn, inBytes / sizeof(float), rank);
    hipStreamSynchronize(stream);

    ncclResult_t r = ncclSuccess;
    for (int it = 0; it < warmup; ++it) {
      switch (prim) {
        case P_AG:
          r = ncclAllGather(dIn, dOut, count, ncclFloat, comm, stream);
          break;
        case P_RS:
          r = ncclReduceScatter(dIn, dOut, count, ncclFloat, ncclSum, comm,
                                stream);
          break;
        case P_A2A:
          r = ncclAllToAll(dIn, dOut, count, ncclFloat, comm, stream);
          break;
        default:
          r = ncclAllReduce(dIn, dOut, count, ncclFloat, ncclSum, comm,
                            stream);
          break;
      }
      if (r != ncclSuccess) die("collective failed");
    }
    hipStreamSynchronize(stream);

    int ok = 1, bitErrs = 0;
    double errMax = 0.0;
    if (doCheck) {
      ok = runCheck(prim, dOut, rank, nranks, size, tol, bitwise, &errMax,
                    &bitErrs, stream, devSamples, devIdx, hostSamples);
    }

    for (int it = 0; it < iters; ++it) {
      hipEventRecord(ev[it], stream);
      switch (prim) {
        case P_AG:
          r = ncclAllGather(dIn, dOut, count, ncclFloat, comm, stream);
          break;
        case P_RS:
          r = ncclReduceScatter(dIn, dOut, count, ncclFloat, ncclSum, comm,
                                stream);
          break;
        case P_A2A:
          r = ncclAllToAll(dIn, dOut, count, ncclFloat, comm, stream);
          break;
        default:
          r = ncclAllReduce(dIn, dOut, count, ncclFloat, ncclSum, comm,
                            stream);
          break;
      }
      if (r != ncclSuccess) die("collective failed");
      hipEventRecord(ev[it + 1], stream);
    }
    hipStreamSynchronize(stream);

    double times[MAX_ITERS];
    for (int it = 0; it < iters; ++it) {
      float ms = 0.0f;
      hipEventElapsedTime(&ms, ev[it], ev[it + 1]);
      times[it] = (double)ms * 1000.0;  // us
    }
    double sorted[MAX_ITERS];
    memcpy(sorted, times, (size_t)iters * sizeof(double));
    for (int a = 1; a < iters; ++a) {  // insertion sort; iters is small
      double v = sorted[a];
      int b = a - 1;
      while (b >= 0 && sorted[b] > v) {
        sorted[b + 1] = sorted[b];
        --b;
      }
      sorted[b + 1] = v;
    }
    double minUs = sorted[0];
    double medUs = iters % 2 ? sorted[iters / 2]
                             : 0.5 * (sorted[iters / 2 - 1] + sorted[iters / 2]);
    double gbps = 0.0;
    if (medUs > 0) gbps = (double)movedBytes / (medUs * 1e-6) / 1e9;

    if (rank == 0) {
      printf("%s,%s,%s,%zu,%d,%d,%.3f,%.3f,%.2f,%d,%.3e,%d\n", variant,
             compressor, kPrimName[prim], size, nranks, iters, minUs, medUs,
             gbps, ok, errMax, bitErrs);
      fflush(stdout);
    }
  }

  // Correctness-only sizes. Timing may be measured at a subset (probe
  // sizes), but every size of the evaluated ladder must still pass the same
  // oracle: one collective + verification, printed as a "check" row.
  for (int ci = 0; ci < ncheck; ++ci) {
    const size_t size = checkSizes[ci];
    bool timed = false;
    for (int si = 0; si < nsizes; ++si) {
      if (sizes[si] == size) timed = true;
    }
    if (timed) continue;
    size_t inBytes, outBytes, movedBytes;
    bufferBytes(prim, size, nranks, &inBytes, &outBytes, &movedBytes);
    (void)outBytes;
    (void)movedBytes;
    size_t count = size / sizeof(float);
    size_t grid = (count + 255) / 256;
    if (grid > 4096) grid = 4096;
    fillKernel<<<grid, 256, 0, stream>>>(dIn, inBytes / sizeof(float), rank);
    hipStreamSynchronize(stream);
    ncclResult_t r = ncclSuccess;
    switch (prim) {
      case P_AG:
        r = ncclAllGather(dIn, dOut, count, ncclFloat, comm, stream);
        break;
      case P_RS:
        r = ncclReduceScatter(dIn, dOut, count, ncclFloat, ncclSum, comm,
                              stream);
        break;
      case P_A2A:
        r = ncclAllToAll(dIn, dOut, count, ncclFloat, comm, stream);
        break;
      default:
        r = ncclAllReduce(dIn, dOut, count, ncclFloat, ncclSum, comm, stream);
        break;
    }
    if (r != ncclSuccess) die("collective failed");
    hipStreamSynchronize(stream);
    int ok = 1, bitErrs = 0;
    double errMax = 0.0;
    if (doCheck) {
      ok = runCheck(prim, dOut, rank, nranks, size, tol, bitwise, &errMax,
                    &bitErrs, stream, devSamples, devIdx, hostSamples);
    }
    if (rank == 0) {
      printf("check,%s,%s,%s,%zu,%d,%.3e,%d\n", variant, compressor,
             kPrimName[prim], size, ok, errMax, bitErrs);
      fflush(stdout);
    }
  }

  for (int i = 0; i <= MAX_ITERS; ++i) hipEventDestroy(ev[i]);
  hipFree(devSamples);
  hipFree(devIdx);
  free(hostSamples);
  return;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  const char* variant = getenv("CALIBRATE_VARIANT");
  const char* compressor = NULL;
  const char* primsArg = "allgather,reducescatter,alltoall,allreduce";
  const char* sizesArg = "8M,32M,128M";
  const char* checkSizesArg = NULL;
  int warmup = 3, iters = 10, doCheck = 1, bitwise = 0;
  float tol = 1e-3f;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--variant") && i + 1 < argc) variant = argv[++i];
    else if (!strcmp(argv[i], "--compressor") && i + 1 < argc) compressor = argv[++i];
    else if (!strcmp(argv[i], "--primitives") && i + 1 < argc) primsArg = argv[++i];
    else if (!strcmp(argv[i], "--sizes") && i + 1 < argc) sizesArg = argv[++i];
    else if (!strcmp(argv[i], "--check-sizes") && i + 1 < argc) checkSizesArg = argv[++i];
    else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--check") && i + 1 < argc) doCheck = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bitwise")) bitwise = 1;
    else if (!strcmp(argv[i], "--tol") && i + 1 < argc) tol = (float)atof(argv[++i]);
  }
  if (!variant) variant = "unnamed";
  if (!compressor) compressor = variant;
  if (iters < 1 || iters > MAX_ITERS) die("bad --iters");
  if (warmup < 0) die("bad --warmup");

  size_t sizes[MAX_SIZES];
  int nsizes = parseList(sizesArg, sizes, MAX_SIZES);
  size_t checkSizes[MAX_SIZES];
  int ncheck = checkSizesArg
      ? parseList(checkSizesArg, checkSizes, MAX_SIZES) : 0;
  int primMask = parsePrims(primsArg);

  int local = 4;
  const char* localEnv = getenv("CALIBRATE_LOCAL_SIZE");
  if (localEnv) local = atoi(localEnv);
  if (local < 1) local = 1;
  if (rank % local >= 4) die("rank maps outside 4 devices");
  if (hipSetDevice(rank % local) != hipSuccess) die("hipSetDevice");
  hipStream_t stream;
  if (hipStreamCreate(&stream) != hipSuccess) die("hipStreamCreate");

  ncclUniqueId id;
  if (rank == 0 && ncclGetUniqueId(&id) != ncclSuccess) die("uniqueId");
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  if (ncclCommInitRank(&comm, nranks, id, rank) != ncclSuccess)
    die("ncclCommInitRank");

  // One big pair of buffers covers every primitive/size up to the cap.
  size_t maxSize = 0;
  for (int i = 0; i < nsizes; ++i)
    if (sizes[i] > maxSize) maxSize = sizes[i];
  for (int i = 0; i < ncheck; ++i)
    if (checkSizes[i] > maxSize) maxSize = checkSizes[i];
  size_t cap = maxSize * (size_t)nranks;
  float* dIn = NULL;
  float* dOut = NULL;
  if (hipMalloc((void**)&dIn, cap) != hipSuccess ||
      hipMalloc((void**)&dOut, cap) != hipSuccess)
    die("hipMalloc (reduce --sizes if this is OOM)");

  if (rank == 0)
    printf("variant,compressor,primitive,size_bytes,nranks,iters,min_us,med_us,gbps,ok,err,bit_errs\n");

  for (int p = 0; p < P_COUNT; ++p) {
    if (!(primMask & (1 << p))) continue;
    runPrim(p, rank, nranks, comm, sizes, nsizes, warmup, iters, variant,
            compressor, doCheck, bitwise, tol, stream, dIn, dOut, cap, cap,
            checkSizes, ncheck);
    MPI_Barrier(MPI_COMM_WORLD);
  }

  hipFree(dIn);
  hipFree(dOut);
  hipStreamDestroy(stream);
  ncclCommDestroy(comm);
  MPI_Finalize();
  return 0;
}
