# rccl-coccl-dcu

**Collective-communication compression for RCCL 2.22.3 on Hygon DCU (gfx936).**

This repository provides the COCCL compression runtime and a versioned integration
patch for Hygon's `custom-rccl` tree. It is a **source-level extension**, not an
`LD_PRELOAD` library: COCCL needs RCCL internal state (`ncclComm`, group depth,
hierarchical communicators) that is not reachable from the public API.

> Status: early public release, developed and validated on 2 nodes × 4 DCU
> (8 ranks). The lossless path (`dietgpu`, `p2p`) is production-shaped for that
> topology; larger scales are supported by the code but not yet measured here.

---

## TL;DR — build and enable lossless compression

```bash
# 1. Get the matching RCCL source (Hygon custom-rccl, branch r-coccl-2.22.3)
git clone http://developer.sourcefind.cn/codes/OpenDAS/custom-rccl.git \
    -b r-coccl-2.22.3 rccl

# 2. Apply the integration patch and drop in the runtime
./scripts/prepare.sh rccl

# 3. Build
cd rccl && make -j"$(nproc)" new
```

Then run any NCCL/RCCL program with:

```bash
export COCCL_ENABLE=1
export COCCL_CONFIG_FILE=/opt/coccl/configs/2n8r-lossless.toml
export LD_LIBRARY_PATH=/path/to/rccl/build-extend:/opt/coccl/plugins:$LD_LIBRARY_PATH
```

All ranks on all nodes must see the same `COCCL_CONFIG_FILE`, the same
`librccl.so`, the same plugin `.so` files, and the same
`NCCL_NCHANNELS_PER_PEER`.

---

## Compatibility

| Component | Version |
|---|---|
| RCCL base | Hygon `custom-rccl`, branch `r-coccl-2.22.3`, commit `75036cd` (AMD RCCL 2.22.3 + DTK patches) |
| DTK | 26.04 |
| ROCm / HIP | 6.3.x |
| GPU arch | gfx936 |
| Compressor plugin ABI | **9** |
| Validated topology | 1 node × 4 DCU, 2 nodes × 4 DCU (uniform ranks per node) |

The exact base commit is recorded in [`BASE`](BASE); `scripts/prepare.sh`
checks it before patching and fails loudly on a mismatch.

---

## Architecture

```
L0  custom-rccl r-coccl-2.22.3      AMD RCCL + Hygon DTK patches (not in this repo)
L1  patches/*.patch                 integration hooks + DCU graph fixes
L2  src/coccl-extend/               compression runtime, policies, pipeline,
                                    buffer management, public plugin SDK (ABI 9)
L3  external plugin .so             optional codecs (dietgpu, ...), dlopen'ed
```

Why a patch and not a preload shim: the runtime intercepts `ncclAllGather`,
`ncclReduceScatter`, `ncclAllReduce`, `ncclAllToAll`, and their grouped forms at
the collective entry point, replaces the transport with compression stages, and
needs `comm->nNodes`, `comm->localRanks`, `comm->nodeRanks`, the group depth, and
the intra/inter child communicators. None of that is exported.

---

## Build from source

Requirements: DTK 26.04 toolchain, `hipcc`, a C++17 compiler, and the RCCL build
dependencies (same as upstream).

```bash
./scripts/prepare.sh /path/to/rccl      # patch + install src/coccl-extend
cd /path/to/rccl
make -j"$(nproc)" new
```

Artifacts:

| Path | Contents |
|---|---|
| `build-extend/librccl.so.1.0` | RCCL with the COCCL entry hooks |
| `build-extend/coccl_plugins/libraw.so` | in-tree passthrough codec |
| `build-extend/coccl_plugins/libp2p.so` | in-tree framed pass-through codec |
| `build-extend/coccl_plugins/lib*.so` | any external plugins installed there |

External codecs come from the companion `coccl-codecs-dcu` repository. Build
the plugin there and copy the shared object into the plugin directory:

```bash
cp /path/to/libdietgpu.so /path/to/rccl/build-extend/coccl_plugins/
```

The file name must be `lib<name>.so` where `<name>` is the name used in
`compressor_plugins.compressors`. `scripts/build.sh` wraps prepare and build,
and `scripts/package.sh` assembles a runnable directory (`lib/`, `plugins/`,
`cfg/`, `check.sh`).

Validation:

```bash
./scripts/check.sh /path/to/rccl     # ldd, exported symbols, dlopen self-test
SMOKE_BIN=/path/to/allgather ./scripts/smoke.sh 1n4r 67108864 5
```

The default 1n4r profile forces compression and therefore needs
`libdietgpu.so` installed; the script refuses to start and names the missing
library if it is absent. For a native-only smoke of a freshly built library
(no codecs yet), pass `SMOKE_CFG=configs/1n4r-native.toml`.

---

## Enabling lossless compression

COCCL is off by default. Two environment variables turn it on:

| Variable | Required | Meaning |
|---|---|---|
| `COCCL_ENABLE` | yes | `1` enables the extension (`0` or unset = native RCCL) |
| `COCCL_CONFIG_FILE` | yes | path to the TOML configuration |

Minimal configuration:

```toml
[runtime]
mode = "normal"
compression_threshold_bytes = 0        # 0 = compress every call

[autotune]
enabled = false
all_gather_algorithm = "oneshot"
reduce_scatter_algorithm = "oneshot"
all_reduce_algorithm = "oneshot"

[pipeline]
depth = 1

[compressor_plugins]
compressors = ["dietgpu"]              # allow-list
library_path = "/opt/coccl/plugins"    # contains libdietgpu.so

[normal.all_gather]
threshold_bytes = 0
[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.inter]
compressor = "dietgpu"

[normal.reduce_scatter]
threshold_bytes = 0
[normal.reduce_scatter.default]
compressor = "dietgpu"
[normal.reduce_scatter.intra]
compressor = "dietgpu"
[normal.reduce_scatter.inter]
compressor = "dietgpu"

[normal.all_reduce]
threshold_bytes = 0
[normal.all_reduce.default]
compressor = "dietgpu"
[normal.all_reduce.intra]
compressor = "dietgpu"
[normal.all_reduce.inter]
compressor = "dietgpu"

[normal.all_to_all]
threshold_bytes = 0
[normal.all_to_all.default]
compressor = "dietgpu"
[normal.all_to_all.intra]
compressor = "dietgpu"
[normal.all_to_all.inter]
compressor = "dietgpu"
```

`library_path` is resolved relative to the configuration file when it is not an
absolute path, so `library_path = "../plugins"` keeps a bundle relocatable.

Run:

```bash
export COCCL_ENABLE=1
export COCCL_CONFIG_FILE=$PWD/cfg/2n8r-lossless.toml
export LD_LIBRARY_PATH=$PWD/lib:$PWD/plugins:$LD_LIBRARY_PATH

mpirun --allow-run-as-root -np 8 --bind-to none \
  --hostfile hostfile --mca plm_rsh_agent /abs/path/rsh.sh \
  -x LD_LIBRARY_PATH -x COCCL_ENABLE -x COCCL_CONFIG_FILE \
  -x NCCL_NCHANNELS_PER_PEER -x NCCL_SOCKET_IFNAME -x NCCL_IB_HCA \
  ./your_nccl_app
```

For production, copy `configs/2n8r-lossless.toml` and use fixed thresholds
instead of `0` (see below). `0` forces compression on every call and is meant
for verification, not deployment.

---

## Threshold semantics

Compression is gated by size:

```text
if (bytes <= threshold_bytes) -> native RCCL
else                          -> compressed path
```

`threshold_bytes` is therefore the **largest size that is still not worth
compressing**, not the smallest compressed size.

Byte accounting differs per collective:

| Collective | `bytes` used by the gate |
|---|---|
| AllGather | `size_per_rank × nRanks` |
| ReduceScatter | `size_per_rank × nRanks` |
| AllToAll | `size_per_peer × nRanks` |
| AllReduce | the reduction size in bytes |

The reference 8-rank configuration uses:

| Collective | `threshold_bytes` | Equivalent |
|---|---|---|
| AllGather | 268435456 (256 MiB) | 32 MiB/rank × 8 |
| ReduceScatter | 536870912 (512 MiB) | 64 MiB/rank × 8 |
| AllToAll | 1073741824 (1 GiB) | 128 MiB/peer × 8 |
| AllReduce | 134217728 (128 MiB) | plain bytes |

`[runtime].compression_threshold_bytes` is a global default; each
`[normal.<op>].threshold_bytes` overrides it. Thresholds were calibrated for
8 ranks; re-measure them when the rank count changes.

---

## Switching compressors

A compressor is a shared object implementing the public ABI-9 SDK. The runtime
finds it by name:

```text
<library_path>/lib<name>.so
```

and only loads names listed in `compressor_plugins.compressors`. A plugin that
fails to load or reports an incompatible ABI aborts communicator
initialisation with a clear `WARN`.

### Policy scopes

Each collective has up to three scopes:

| Scope | Used by |
|---|---|
| `default` | flat / oneshot algorithms, including multi-node communicators with one rank per node |
| `intra` | the intra-node leg of hierarchical algorithms (twoshot, tripleshot) |
| `inter` | the inter-node leg of hierarchical algorithms |

Hierarchical algorithms require `nNodes > 1`, `localRanks > 1`, and a uniform
number of ranks per node. When they are not available the call falls back to
flat/oneshot, which reads `default` — so **configure `default` as well as
`intra`/`inter`** for any multi-node deployment. If the candidate set is empty,
the runtime emits a once-per-`(comm, op, reason)` warning and runs native.

Switch codecs per scope, for example AllReduce with the zero-copy framed
pass-through instead of a real codec:

```toml
[normal.all_reduce]
threshold_bytes = 134217728
[normal.all_reduce.default]
compressor = "p2p"
[normal.all_reduce.intra]
compressor = "p2p"
[normal.all_reduce.inter]
compressor = "p2p"
```

Disable one scope explicitly:

```toml
[normal.reduce_scatter.intra]
enabled = false
```

Pass codec-specific options through `config`:

```toml
[normal.all_gather.inter]
compressor = "dietgpu"
[normal.all_gather.inter.config]
probBits = 10
```

### Built-in and external codecs

| Name | Lossless | Source | Notes |
|---|---|---|---|
| `dietgpu` | yes, bytewise | separate `coccl-codecs-dcu` repo (external sources) | AG/A2A and integer reductions are bit-identical; float reductions differ only by summation order |
| `p2p` | yes, no compression | in-tree `extensions/compressor_plugin/p2p` | framed pass-through; cheaper than a codec on AllReduce |
| `raw` | yes, passthrough | in-tree `extensions/compressor_plugin/raw` | reference / test fixture |
| `sdp4bit` | **no, lossy** | separate repo | experimental; not recommended for training |

To add your own codec, see [`docs/compressor-abi.md`](docs/compressor-abi.md)
and the public headers under
`src/coccl-extend/include/compressor_plugin/`.

---

## Environment variables

### COCCL

| Variable | Values | Default | Purpose |
|---|---|---|---|
| `COCCL_ENABLE` | `0`, `1` | off | master switch; only the literal `1` enables |
| `COCCL_CONFIG_FILE` | path | — | TOML config; required when enabled |
| `COCCL_BUFFER_BACKEND` | `legacy`, `vmm`, `auto`, `eager` | `legacy` | buffer allocator backend; overrides `[buffer].backend` |
| `COCCL_PIPELINE_TRACE` | `0`, non-zero | off | host-side per-stage timing |
| `COCCL_STAGE_GPU_TIME` | `0`, non-zero | off | per-stage GPU timing |
| `COCCL_P6_FULL_SCRATCH` | `1` | off | rollback to the pre-P6 full-workspace decode (high memory) |
| `COCCL_AG_TWOSHOT` | `1` | off | legacy compatibility: treat as an explicit twoshot request |
| `COCCL_AG_TWOSHOT_LEGS` | `inter`, `intra` | empty | **diagnostic only** — runs one leg; results are wrong |
| `COCCL_RS_TWOSHOT_LEGS` | `inter`, `intra` | empty | **diagnostic only** — runs one leg; results are wrong |
| `COCCL_AR_FLAT_AG` | `1` | off | A/B diagnostic: restore the flat all-gather in tripleshot AllReduce |

There is **no** `COCCL_PLUGIN_PATH`. The plugin directory comes only from
`compressor_plugins.library_path`.

### RCCL that must match across nodes

| Variable | Why |
|---|---|
| `NCCL_NCHANNELS_PER_PEER` | must be identical on every node, or bootstrap/connection setup can stall or truncate |
| `NCCL_SOCKET_IFNAME` | cluster-specific |
| `NCCL_IB_HCA` | cluster-specific |
| `NCCL_DEBUG`, `NCCL_DEBUG_SUBSYS` | troubleshooting |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | recommended on DCU (RCCL startup warning otherwise) |

---

## Correctness and losslessness

What is verified for `dietgpu`:

- **AllGather / AllToAll (pure data movement):** byte-identical to native,
  including 16.7M adversarial full 32-bit words (NaN, denormal, Inf) with zero
  bit errors.
- **Integer ReduceScatter / AllReduce:** bit-identical to native, including the
  full 8-rank framed path.
- **Float ReduceScatter / AllReduce:** may differ from native, but only because
  of floating-point summation order. The codec introduces no bit change. The
  measured difference was `4.8e-7` absolute on results of magnitude ~3
  (≈2 ulp), and the compressed result matched a fixed sequential fp32 sum while
  native matched the reverse order.

Claim precisely: **the codec and transport are lossless; float reduction is
still an ordinary fp add with a different association order, and native RCCL
itself changes float bits when it switches between ring and tree.**

Validation configurations and test programs live in `configs/` and `tests/`.

---

## Troubleshooting

Every native fallback is logged once per `(communicator, operation, reason)`
as:

```text
COCCL native fallback comm=0x... op=N reason=<reason>[: detail]
```

| `reason` | Meaning | Action |
|---|---|---|
| `threshold` | size did not exceed `threshold_bytes` | expected; set `0` to force compression |
| `auto-threshold` | the experimental cost model declined | use fixed thresholds in production |
| `unsupported-shape` | alignment / divisibility / layout not supported | adjust the call or accept native |
| `unsupported-datatype` | no codec claims this dtype | expected for e.g. bf16 without a bf16 codec |
| `unavailable-algorithm` | no algorithm candidate | add the missing `default` scope; check uniform ranks per node |
| `plugin-rejected` | the codec refused this call (e.g. no size bound) | the whole call runs native; upgrade the plugin |
| `algorithm-selection` | selector fell back | inspect `[autotune]` and pinned algorithms |

Common deployment mistakes:

- `COCCL_ENABLE=1` without `COCCL_CONFIG_FILE` → extension stays off with a
  warning.
- `librccl.so` and plugins differ between nodes → dlopen failure or ABI
  rejection.
- `NCCL_NCHANNELS_PER_PEER` differs between nodes → cross-node hang.
- Config lists a compressor that is not present in `library_path` → communicator
  init fails.

---

## Scaling beyond the validated topology

- Hierarchical algorithms require a **uniform** number of ranks per node. Mixed
  layouts run, but fall back to native/flat and lose compression.
- Pipeline temporary memory scales with
  `frameStride × ringFrames × nRanks`. The default VMM window is sized for
  8 ranks; larger jobs need a larger `[buffer].window_bytes`.
- The DCU driver currently caps cumulative per-process virtual reservations at
  2 GiB; very large messages can fail to reserve regardless of configuration.
- Re-calibrate `threshold_bytes` for the new rank count before trusting
  performance.

---

## License

BSD-3-Clause. This work is derived from NVIDIA COCCL and AMD RCCL; see
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for the original copyrights and the
list of modifications. External codecs are licensed separately.
