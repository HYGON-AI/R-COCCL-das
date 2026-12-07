# Integration patch

`rccl-2.22.3-coccl-hooks.patch` is the L1 layer: the edits RCCL needs so the
COCCL runtime can intercept collectives and access communicator internals.

It is generated against Hygon `custom-rccl` branch `r-coccl-2.22.3`, commit
`75036cd` (AMD RCCL 2.22.3 plus DTK patches), and is applied by
`scripts/prepare.sh`.

What it changes:

- build wiring: compiles `src/coccl-extend` into `librccl.so` and adds the
  `new` / `off` build targets;
- entry hooks: `ncclGroupStart`/`ncclGroupEnd` and the collective entry points
  (`ncclAllGather`, `ncclReduceScatter`, `ncclAllReduce`, `ncclAllToAll`) gain
  a `COCCL_IMPL_EXTEND`-guarded dispatch into the runtime;
- DCU graph fixes required by the compression path;
- device codegen adjustments needed by the DCU toolchain.

The runtime itself is not in the patch; `prepare.sh` copies `src/coccl-extend`
into the tree after applying it. Keeping the two separate makes the vendor diff
small and reviewable.
