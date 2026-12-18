# Architecture

COCCL adds a lossless compression path to RCCL collectives on Hygon HCU. It is
a **source-level extension**: the integration patch edits RCCL entry points and
the runtime is compiled into `librccl.so`. It is not an `LD_PRELOAD` shim.

## Why a source patch

To replace the transport of a collective the runtime needs state that RCCL does
not export:

- `ncclComm` internals: `nRanks`, `nNodes`, `localRanks`, `rankToNode`,
  `rankToLocalRank`, `nodeRanks`, `cudaDev`, `bootstrap`, `commHash`,
  `p2pChunkSize`, `p2pnChannels`, `p2pnChannelsPerPeer`, `nChannels`,
  `maxThreads`, `maxLocalRanks`, `collNetSupport`, `nvlsSupport`;
- non-exported symbols such as `ncclGroupDepth` and `ncclTransportP2pSetup`;
- internal headers `comm.h`, `group.h`, `collectives.h`, whose struct layouts
  are fixed at compile time.

A public-API wrapper cannot see any of that, so the extension is compiled inside
the RCCL tree. Only codecs are true binary plugins (`lib*.so`, loaded with
`dlopen`).

## Layers

```
L0  custom-rccl r-coccl-2.22.3        AMD RCCL 2.22.3 + Hygon DTK patches
L1  patches/*.patch                   entry hooks + HCU graph fixes
L2  src/coccl-extend/                 runtime: policies, algorithms, pipeline,
                                      buffers, public compressor SDK (ABI 9)
L3  lib<codec>.so                     external codecs, dlopen'ed at init
```

The reproduction entry point is `ncclGroupStart`/`ncclGroupEnd` plus the
collective calls (`ncclAllGather`, `ncclReduceScatter`, `ncclAllReduce`,
`ncclAllToAll`). The hooks:

1. decide whether the call is supported and exceeds its threshold;
2. choose an algorithm (flat/oneshot or hierarchical twoshot/tripleshot);
3. run compression, transport, and decompression as a pipeline over slices;
4. fall back to the original RCCL path, with a once-per-`(comm, op, reason)`
   warning, whenever anything is unsupported.

## Algorithms and scopes

| Algorithm | Used by | Legs |
|---|---|---|
| `oneshot` / flat | any communicator | one compressed copy per peer |
| `twoshot` | AllGather, ReduceScatter | intra-node leg + inter-node leg |
| `tripleshot` | AllReduce | reduce-scatter, all-to-all, all-gather |

Hierarchical algorithms require `nNodes > 1`, `localRanks > 1`, and a uniform
number of ranks per node; otherwise the call uses the flat path. Policies are
selected per scope:

| Scope | Applies to |
|---|---|
| `default` | flat/oneshot path (also the fallback for multi-node with one rank per node) |
| `intra` | intra-node leg of hierarchical algorithms |
| `inter` | inter-node leg of hierarchical algorithms |

Because the fallback path reads `default`, multi-node configurations must set
`default` as well as `intra`/`inter`.

## Buffers

| Backend | Behavior |
|---|---|
| `legacy` (default) | per-call workspace from the RCCL pool |
| `eager` | pre-reserved blocks, no VA growth |
| `vmm` | HIP VMM with a process-level VA window; mappings are appended and never remapped |
| `auto` | `vmm` where usable, `legacy` otherwise |

Constraints enforced by the runtime:

- a VMM block is **never** passed to `ncclCommRegister`;
- the VA window avoids the DTK 26.04 limit on outstanding
  `hipMemAddressReserve` calls (~2 GiB per process);
- `buffer.window_bytes = 0` disables the window and returns to the per-size
  reservation path (only for debugging).

## Compressor plugins

The public SDK is `src/coccl-extend/include/compressor_plugin/` and the ABI
version is 9. A plugin is a shared object that exports
`cocclGetCompressorPlugin`; the runtime resolves

```
<compressor_plugins.library_path>/lib<name>.so
```

only for names listed in `compressor_plugins.compressors`. See
[compressor-abi.md](compressor-abi.md).

## Versioning

The patch is pinned to RCCL 2.22.3 (`BASE`). `core/compat/` is reserved for a
per-version adapter that would isolate all internal-header access if another
RCCL version has to be supported; at present it only contains a compile-time
version guard. `scripts/prepare.sh` checks the version and the base commit
before patching.
