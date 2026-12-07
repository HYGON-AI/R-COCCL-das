// AllGather bit-pattern test: random 32-bit words (incl. NaN/denormal/Inf),
// no arithmetic. Verifies the compressor round-trip is bytewise lossless.
//   mpirun -np N ./agbit <elements_per_rank>
#include <mpi.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  size_t count = argc > 1 ? (size_t)strtoull(argv[1], NULL, 0) : (1u << 20);
  size_t bytes = count * 4;

  hipSetDevice(rank % 4);
  hipStream_t stream;
  hipStreamCreate(&stream);

  uint32_t* hSend = (uint32_t*)malloc(bytes);
  // xorshift32, seeded per rank: covers the full 32-bit space, so NaNs,
  // denormals, infinities and every exponent are represented.
  uint32_t s = 0x9e3779b9u ^ (uint32_t)rank * 0x85ebca6bu;
  for (size_t i = 0; i < count; ++i) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    hSend[i] = s;
  }
  uint32_t* hWant = (uint32_t*)malloc(bytes * (size_t)nranks);
  for (int r = 0; r < nranks; ++r) {
    // deterministic stream for rank r
    uint32_t t = 0x9e3779b9u ^ (uint32_t)r * 0x85ebca6bu;
    for (size_t i = 0; i < count; ++i) {
      t ^= t << 13; t ^= t >> 17; t ^= t << 5;
      hWant[(size_t)r * count + i] = t;
    }
  }
  uint32_t *dSend = NULL, *dRecv = NULL;
  hipMalloc(&dSend, bytes);
  hipMalloc(&dRecv, bytes * (size_t)nranks);
  hipMemcpy(dSend, hSend, bytes, hipMemcpyHostToDevice);

  ncclUniqueId id;
  if (rank == 0) ncclGetUniqueId(&id);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  if (ncclCommInitRank(&comm, nranks, id, rank) != ncclSuccess) MPI_Abort(MPI_COMM_WORLD, 1);
  for (int it = 0; it < 3; ++it) {
    if (ncclAllGather(dSend, dRecv, count, ncclInt32, comm, stream) != ncclSuccess)
      MPI_Abort(MPI_COMM_WORLD, 1);
  }
  hipStreamSynchronize(stream);
  uint32_t* hRecv = (uint32_t*)malloc(bytes * (size_t)nranks);
  hipMemcpy(hRecv, dRecv, bytes * (size_t)nranks, hipMemcpyDeviceToHost);

  size_t bad = 0;
  for (int r = 0; r < nranks; ++r)
    for (size_t i = 0; i < count; ++i)
      if (hRecv[(size_t)r * count + i] != hWant[(size_t)r * count + i]) ++bad;
  int allbad = 0;
  MPI_Allreduce(&bad, &allbad, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0)
    printf("AGBIT ranks=%d elems/rank=%zu words=%zu bit-errors=%d\n",
           nranks, count, count * (size_t)nranks, (int)allbad);

  hipFree(dSend); hipFree(dRecv); hipStreamDestroy(stream);
  ncclCommDestroy(comm);
  free(hSend); free(hWant); free(hRecv);
  MPI_Finalize();
  return allbad == 0 ? 0 : 1;
}
