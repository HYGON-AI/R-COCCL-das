#include "extensions/primitives/coccl_hierarchical_reduction.h"

#include "core/runtime/coccl_prepared_call.h"
#include "comm.h"

namespace {

void append(cocclPipelineStage stage, cocclPipelineStage* stages,
            int* count) {
  stages[(*count)++] = stage;
}

}  // namespace

int cocclBuildHierarchicalReduction(
    const cocclPreparedCall* prepared, ncclComm_t intraComm,
    ncclComm_t interComm, void* finalCompressor,
    cocclPipelineStage* stages, const cocclCollectiveConfig* config) {
  void* const intra =
      prepared->compressors.get(cocclCompressionScope::Intra);
  void* const inter =
      prepared->compressors.get(cocclCompressionScope::Inter);
  int count = 0;

  if (intra != nullptr) {
    append(cocclPipelineCompress(intra), stages, &count);
    append(cocclPipelineAllToAll(intraComm, config), stages, &count);
    if (inter != nullptr) {
      append(cocclPipelineDecompReduceComp(
                 (size_t)intraComm->nRanks, inter),
             stages, &count);
    } else {
      append(cocclPipelineDecompressReduce(
                 (size_t)intraComm->nRanks),
             stages, &count);
    }
  } else {
    append(cocclPipelineReduceScatter(intraComm, config), stages, &count);
    if (inter != nullptr) {
      append(cocclPipelineCompress(inter), stages, &count);
    }
  }

  if (inter != nullptr) {
    append(cocclPipelineAllToAll(interComm, config), stages, &count);
    if (finalCompressor != nullptr) {
      append(cocclPipelineDecompReduceComp(
                 (size_t)interComm->nRanks, finalCompressor),
             stages, &count);
    } else {
      append(cocclPipelineDecompressReduce(
                 (size_t)interComm->nRanks),
             stages, &count);
    }
  } else {
    append(cocclPipelineReduceScatter(interComm, config), stages, &count);
    if (finalCompressor != nullptr) {
      append(cocclPipelineCompress(finalCompressor), stages, &count);
    }
  }

  return count;
}
