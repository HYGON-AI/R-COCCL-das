# Integration patch

`rccl-2.22.3-coccl-hooks.patch` is the L1 layer: the edits RCCL needs so the
COCCL runtime can intercept collectives and access communicator internals.

It is generated against the public Hygon `rccl-dtk` repository
(`https://github.com/HYGON-AI/rccl-dtk`), branch `dtk-26.04`, commit
`5c890362fee6dedf3a8febc00cc15bbb3a18199e` (AMD RCCL 2.22.3 plus Hygon DTK
patches), and is applied by `scripts/prepare.sh` (or `make prepare`).

What it changes:

- build wiring: compiles `src/coccl-extend` into `librccl.so` and adds the
  `new` / `legacy` / `off` build targets plus the single-plugin `p2p` / `raw`
  targets;
- entry hooks: `ncclGroupStart`/`ncclGroupEnd` and the collective entry points
  (`ncclAllGather`, `ncclReduceScatter`, `ncclAllReduce`, `ncclAllToAll`) gain
  a `COCCL_IMPL_EXTEND`-guarded dispatch into the runtime;
- HCU graph fixes required by the compression path;
- device codegen adjustments needed by the HCU toolchain.

This release line uses `make new` (`COCCL_IMPL=extend`) only; `make legacy`
builds the legacy HCU layer for the development tree and is not supported by
the public runtime or tests.

Adaptation notes for `dtk-26.04`: `CMakeLists.txt` targets `project(rccl
LANGUAGES C CXX)`, keeps `SUPPORT_PLUGINS_SHCA`, and preserves the upstream
multi-architecture `DEFAULT_GPUS` list; `src/graph/topo.cc` adds `0x0b4000` next to the existing PCI
class entries; `src/nccl.h.in` needs no end-of-file change. `dtk-26.04`
already manages per-peer P2P channels in `src/enqueue.cc` through its
auto-per-peer switch, so the earlier standalone `P2pInvalid` hunk is not
carried (only the two `UserAlgo` guards are added there).

The runtime itself is not in the patch; `prepare.sh` copies `src/coccl-extend`
into the tree after applying it. Keeping the two separate makes the vendor diff
small and reviewable.
