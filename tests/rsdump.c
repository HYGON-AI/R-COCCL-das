// Dedicated ReduceScatter dump helper: each rank writes its own recv buffer to
// a per-rank file, avoiding CC-Bench's multi-writer race for RS dumps.
//   mpirun -np N ./rsdump <int|float> <recv_bytes_per_rank> <outdir> <tag>
#include <mpi.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char* what) {
  fprintf(stderr, "rsdump: %s failed\n", what);
  MPI_Abort(MPI_COMM_WORLD, 1);
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  if (argc < 5) {
    if (rank == 0) fprintf(stderr, "usage: %s int|float recv_bytes outdir tag\n", argv[0]);
    MPI_Finalize();
    return 2;
  }
  const int isFloat = strcmp(argv[1], "float") == 0;
  const size_t recvBytes = (size_t)strtoull(argv[2], NULL, 0);
  const char* outdir = argv[3];
  const char* tag = argv[4];
  const size_t esz = isFloat ? 4 : 4;
  const size_t recvCount = recvBytes / esz;
  const size_t sendCount = recvCount * (size_t)nranks;

  hipSetDevice(rank % 4);
  hipStream_t stream;
  hipStreamCreate(&stream);
  void* dSend = NULL;
  void* dRecv = NULL;
  hipMalloc(&dSend, sendCount * esz);
  hipMalloc(&dRecv, recvCount * esz);

  // Deterministic, per-rank distinct, codec-hostile payload.
  if (isFloat) {
    float* h = (float*)malloc(sendCount * esz);
    for (size_t i = 0; i < sendCount; ++i) {
      uint32_t x = (uint32_t)(i * 2654435761u + (uint32_t)rank * 97u);
      h[i] = ((float)(x % 1000000u) / 1000000.0f) * 2.0f - 1.0f;
    }
    hipMemcpy(dSend, h, sendCount * esz, hipMemcpyHostToDevice);
    free(h);
  } else {
    int* h = (int*)malloc(sendCount * esz);
    for (size_t i = 0; i < sendCount; ++i) {
      uint32_t x = (uint32_t)(i * 2654435761u + (uint32_t)rank * 97u);
      h[i] = (int)(x % 2000001u) - 1000000;
    }
    hipMemcpy(dSend, h, sendCount * esz, hipMemcpyHostToDevice);
    free(h);
  }

  ncclUniqueId id;
  if (rank == 0) ncclGetUniqueId(&id);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  if (ncclCommInitRank(&comm, nranks, id, rank) != ncclSuccess) die("ncclCommInitRank");

  for (int it = 0; it < 3; ++it) {
    ncclResult_t r = ncclReduceScatter(dSend, dRecv, recvCount,
                                       isFloat ? ncclFloat : ncclInt, ncclSum,
                                       comm, stream);
    if (r != ncclSuccess) die("ncclReduceScatter");
  }
  hipStreamSynchronize(stream);

  void* h = malloc(recvCount * esz);
  hipMemcpy(h, dRecv, recvCount * esz, hipMemcpyDeviceToHost);
  char path[1024];
  snprintf(path, sizeof(path), "%s/%s_r%d.bin", outdir, tag, rank);
  FILE* f = fopen(path, "wb");
  if (!f) die("fopen");
  if (fwrite(h, esz, recvCount, f) != recvCount) die("fwrite");
  fclose(f);
  free(h);

  ncclCommDestroy(comm);
  hipFree(dSend);
  hipFree(dRecv);
  hipStreamDestroy(stream);
  MPI_Finalize();
  return 0;
}
