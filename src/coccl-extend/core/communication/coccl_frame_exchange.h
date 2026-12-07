#ifndef COCCL_FRAME_EXCHANGE_H_
#define COCCL_FRAME_EXCHANGE_H_

#include "compressor_plugin/detail/coccl_compressor_abi.h"
#include "nccl.h"

#include <stddef.h>

// One already-sized byte exchange. Zero disables that direction, allowing
// Send and Recv entries to share the same batch representation.
struct cocclFrameExchange {
  int peer;
  const void* sendSlot;
  void* recvSlot;
  size_t sendBytes;
  size_t recvBytes;
  size_t slotBytes;
  ncclComm_t comm;
  cudaStream_t stream;
};

bool cocclFrameMetadataValid(
    const cocclCompressorFrameMetadata& metadata,
    size_t frameStrideBytes);

ncclResult_t cocclBuildAllToAllFrameExchanges(
    const void* sendBase, void* recvBase, size_t frames,
    size_t frameStrideBytes, ncclComm_t comm, cudaStream_t stream,
    const cocclCompressorFrameMetadata* sendMetadata,
    const cocclCompressorFrameMetadata* recvMetadata,
    cocclFrameExchange* exchanges, size_t exchangeCapacity,
    size_t* exchangeCount);

ncclResult_t cocclBuildAllGatherFrameExchanges(
    const void* sendBase, void* recvBase, size_t localFrames,
    size_t frameStrideBytes, ncclComm_t comm, cudaStream_t stream,
    const cocclCompressorFrameMetadata* sendMetadata,
    const cocclCompressorFrameMetadata* recvMetadata,
    cocclFrameExchange* exchanges, size_t exchangeCapacity,
    size_t* exchangeCount);

// P2b frame ring: builds the exchanges of one all-gather wave. Wave `wave`
// sends this rank's frame `wave` to every peer and receives every peer's frame
// `wave`, so a wave always covers all peers. That keeps both directions of a
// peer pair inside the same group -- the same shape the full exchange has --
// which the lazily established p2p connections need: splitting an all-gather by
// peer instead leaves each pair half-connected per group and deadlocks in
// ncclTransportP2pSetup. The receive slot of peer p is
// (wave % waves) * nRanks + p, i.e. ringFrames must be waves * nRanks.
ncclResult_t cocclBuildAllGatherFrameExchangeWave(
    const void* sendBase, void* recvBase, size_t localFrames,
    size_t frameStrideBytes, size_t ringFrames, size_t waves, size_t wave,
    ncclComm_t comm, cudaStream_t stream,
    const cocclCompressorFrameMetadata* sendMetadata,
    const cocclCompressorFrameMetadata* recvMetadata,
    cocclFrameExchange* exchanges, size_t exchangeCapacity,
    size_t* exchangeCount);

ncclResult_t cocclCommitFrameExchange(
    const cocclFrameExchange* exchanges, size_t count);

#endif
