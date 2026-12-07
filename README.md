# rccl-coccl-dcu

**Lossless collective-communication compression for RCCL 2.22.3 on Hygon DCU (gfx936).**

RCCL is the communication library that moves data between DCUs and between nodes
in a cluster (AllGather, ReduceScatter, AllReduce, AllToAll, ...). On a slow
inter-node link, a large part of a training step is spent moving bytes that do
not need to be sent at full width. This project compresses those bytes on the
source DCU, sends the smaller buffer, and decompresses on the destination,
without changing your application code.

With the recommended codec (`dietgpu`) the data is **bytewise lossless**: what
arrives is identical to what native RCCL would have delivered. See
[§6](#6-lossless-compression-what-is-actually-guaranteed) for the exact
guarantees.

This repository is the **runtime**. The actual codecs live in the companion
repository **`coccl-codecs-dcu`**. You need both to run real compression:

```
  rccl-coccl-dcu (this repo)                coccl-codecs-dcu
  ──────────────────────────                ─────────────────
  patches RCCL, builds librccl.so           builds libdietgpu.so
  ships raw / p2p pass-through codecs  <──  (copy the .so into the plugin dir)
  loads codecs with dlopen
```

---

## Where to start

| I want to... | Section |
|---|---|
| Understand what this does | [§1](#1-what-this-project-does) |
| Build it from scratch | [§3](#3-build-step-by-step) |
| Check that it works | [§4](#4-verify-the-build) |
| Turn compression on | [§5](#5-turning-on-compression-the-short-recipe) |
| Switch or install a compressor | [§7](#7-choosing-and-switching-compressors) |
| Configure every environment variable | [§9](#9-environment-variables) |
| Fix an error | [§11](#11-troubleshooting) |

---

## 1. What this project does

A collective operation such as `ncclAllGather` sends every rank's data to every
other rank. RCCL moves those bytes over PCIe (intra-node) and RDMA/HCA
(inter-node). The bytes are compressed *before* transport and decompressed
*after* arrival:

```
        rank 0              network / PCIe               rank 1
  ┌───────────────┐        ┌──────────────┐        ┌───────────────┐
  │ your buffer   │        │  compressed  │        │ your buffer   │
  │ (full size)   │──codec─▶   payload    │──codec─▶ (full size)   │
  └───────────────┘        └──────────────┘        └───────────────┘
```

Two consequences for a beginner:

- **Nothing changes in your program.** You still call `ncclAllGather` etc. The
  compression is selected by a configuration file and two environment
  variables.
- **Compression costs DCU time.** It only pays off for messages that are large
  enough. The configuration has a per-collective size gate (`threshold_bytes`);
  smaller messages stay on native RCCL. For a single node × 4 DCU there is
  usually no gain at all, which is why the shipped single-node profile disables
  compression.

### Why does this need a patched RCCL instead of `LD_PRELOAD`?

The compression pipeline replaces RCCL's internal transport and needs
`ncclComm` internals (node layout, child communicators, group depth) that RCCL
does not export. COCCL is therefore compiled **into** `librccl.so` through the
patch in [`patches/`](patches/). After the build you simply use that
`librccl.so` instead of the system one — the application does not link against
COCCL directly.

### The two repositories

| Repository | What it contains | Do I need it? |
|---|---|---|
| `rccl-coccl-dcu` (this) | RCCL integration patch, compression runtime, build scripts, reference configs, in-tree `raw`/`p2p` pass-through codecs | yes, always |
| `coccl-codecs-dcu` | real codecs: `dietgpu` (lossless, recommended) and `sdp4bit` (lossy, experimental) | yes, if you want non-trivial compression |

Without `coccl-codecs-dcu` the library still builds and runs, but the only
codecs available are pass-through (`p2p`, `raw`), which save no bytes.

---

## 2. Requirements

| Component | Requirement |
|---|---|
| Hardware | Hygon DCU, gfx936 |
| Software stack | DTK 26.04 (`hipcc`), ROCm/HIP 6.3.x, C++17 compiler |
| RCCL source | Hygon `custom-rccl`, branch `r-coccl-2.22.3`, commit `75036cd` |
| Build tools | `git`, `cmake` ≥ 3.21, GNU make |
| Optional | an MPI launcher and a CC-Bench-compatible AllGather binary (only for the smoke test in [§4](#4-verify-the-build)) |

The exact base commit is recorded in [`BASE`](BASE). `scripts/prepare.sh`
checks both the RCCL version and the commit and refuses to patch anything else
(override with `COCCL_ALLOW_BASE_MISMATCH=1` only if you know what you are
doing).

Recommended directory layout — the codec build script assumes the two
repositories are side by side:

```
workspace/
├── rccl-coccl-dcu/          this repository
├── coccl-codecs-dcu/        codec repository
└── rccl/                    the patched RCCL source tree
```

---

## 3. Build step by step

All commands below assume you start in the directory that contains the two
repositories. The build takes several minutes; the RCCL tree is large.

### 3.1 Get the matching RCCL source

```bash
git clone http://developer.sourcefind.cn/codes/OpenDAS/custom-rccl.git \
    -b r-coccl-2.22.3 rccl
cd rccl
git log --oneline -1          # should show 75036cd
cd ..
```

If you already have a `custom-rccl` checkout on branch `r-coccl-2.22.3`, use it
instead — but it must be at `75036cd` and it must be clean (`git status`).

### 3.2 Apply the integration patch and install the runtime

```bash
./rccl-coccl-dcu/scripts/prepare.sh rccl
```

What this does:

1. verifies `makefiles/version.mk` says 2.22.3 and (for git trees) that HEAD is
   `75036cd`;
2. applies `patches/rccl-2.22.3-coccl-hooks.patch`;
3. copies this repository's `src/coccl-extend/` into `rccl/src/coccl-extend/`.

`git apply` may print whitespace warnings from the patch; they are harmless.

### 3.3 Build RCCL

```bash
./rccl-coccl-dcu/scripts/build.sh rccl "$(nproc)"
```

This is a wrapper around `cd rccl && make -j"$(nproc)" new`. You can run the
`make` yourself; the build finishes with a line like
`[100%] Built target rccl` (roughly 8 minutes on 64 threads).

Artifacts:

| Path (inside `rccl/`) | What it is |
|---|---|
| `build-extend/librccl.so.1.0` | RCCL with the COCCL hooks — **the library you will run** |
| `build-extend/coccl_plugins/libraw.so` | in-tree pass-through codec (test fixture) |
| `build-extend/coccl_plugins/libp2p.so` | in-tree framed pass-through codec (no byte savings) |

### 3.4 Build the codecs (optional but recommended)

```bash
cd coccl-codecs-dcu
COCCL_ROOT=$PWD/../rccl-coccl-dcu/src/coccl-extend \
NCCL_INCLUDE=$PWD/../rccl/build-extend/include \
make -j"$(nproc)"
cd ..
```

This produces `coccl-codecs-dcu/build/libdietgpu.so` and
`build/libsdp4bit.so`. Details and troubleshooting are in that repository's
README.

### 3.5 Put the codec where the runtime can find it

The runtime looks for a codec named `NAME` at `<library_path>/libNAME.so`.
Copy the codec into the build tree's plugin directory:

```bash
cp coccl-codecs-dcu/build/libdietgpu.so rccl/build-extend/coccl_plugins/
```

That directory is the default `library_path` used by the smoke test. For a
packaged deployment see [§10](#10-package-and-deploy).

> The file name matters. `libdietgpu.so` is loaded only when the configuration
> lists `dietgpu` in `compressor_plugins.compressors`.

---

## 4. Verify the build

Three checks, from cheapest to most complete.

### 4.1 Library sanity check

```bash
./rccl-coccl-dcu/scripts/check.sh rccl
```

Checks dependencies (`ldd`), the plugin entry symbol
(`cocclGetCompressorPlugin`), and `dlopen` of the library and every plugin.
Expected last line:

```
COCCL_CHECK: PASS
```

### 4.2 Native smoke (no codec needed)

Needs an AllGather benchmark binary. Any CC-Bench-compatible `allgather` works;
the scripts accept the CC-Bench flags (`-d float -L <bytes> -i <iters> ...`).

```bash
SMOKE_BIN=/path/to/allgather \
SMOKE_CFG=$PWD/rccl-coccl-dcu/configs/1n4r-native.toml \
./rccl-coccl-dcu/scripts/smoke.sh 1n4r 67108864 5
```

This runs 4 ranks on the local node with compression disabled. Expected:

```
RESULT rank=0 correct=yes ...
COCCL_SMOKE: PASS
```

### 4.3 Compressed smoke (dietgpu)

Only after step 3.5:

```bash
SMOKE_BIN=/path/to/allgather \
./rccl-coccl-dcu/scripts/smoke.sh 1n4r 67108864 5
```

The default 1n4r profile forces every call through `dietgpu`, so this proves
compress → transport → decompress works. It also verifies that the received
data matches (every rank must print `correct=yes` / `Correct: YES`). Single-node
compression is slower than native; this run is for correctness, not speed.

If the script aborts with `needs plugins: libdietgpu.so`, you skipped step 3.5.

For two nodes, see [§5.3](#53-multi-node-run).

---

## 5. Turning on compression (the short recipe)

### 5.1 Two environment variables

| Variable | Value | Meaning |
|---|---|---|
| `COCCL_ENABLE` | `1` | master switch; any other value (or unset) leaves native RCCL |
| `COCCL_CONFIG_FILE` | `/path/to/file.toml` | which codecs, sizes, algorithms |
| `LD_LIBRARY_PATH` | must contain the directory with the **built** `librccl.so` | otherwise the loader picks the system RCCL |

Run your program exactly as before, with these variables exported (and passed
through `mpirun` with `-x` if you use one).

### 5.2 Single node

```bash
source /opt/coccl/env.sh                       # packaged bundle (see §10)
export COCCL_CONFIG_FILE=/opt/coccl/cfg/1n4r-smoke.toml
mpirun --allow-run-as-root -np 4 -x LD_LIBRARY_PATH -x COCCL_ENABLE \
       -x COCCL_CONFIG_FILE ./your_app
```

On one node compression costs more than it saves; use this only to verify that
the path works. The reference single-node profile disables compression.

### 5.3 Multi-node run

All nodes must use the **same** `librccl.so`, the **same** plugin `.so` files,
the **same** configuration file content, and the **same**
`NCCL_NCHANNELS_PER_PEER`. A mismatch can produce a hang or corrupt setup.

```bash
source /opt/coccl/env.sh
export COCCL_CONFIG_FILE=/opt/coccl/cfg/2n8r-lossless.toml

mpirun --allow-run-as-root -np 8 --bind-to none --hostfile hostfile \
  --mca plm_rsh_agent /absolute/path/to/rsh.sh \
  -x LD_LIBRARY_PATH -x COCCL_ENABLE -x COCCL_CONFIG_FILE \
  -x NCCL_NCHANNELS_PER_PEER -x NCCL_SOCKET_IFNAME -x NCCL_IB_HCA \
  ./your_app
```

`--mca plm_rsh_agent` must be an **absolute** path. A relative `rsh.sh` makes
remote launch fail with a confusing `lost communication` error.

`configs/2n8r-lossless.toml` is a deployment profile: it only compresses
messages above calibrated size thresholds. `configs/2n8r-lossless-forced.toml`
compresses everything and is meant for verification.

---

## 6. Lossless compression: what is actually guaranteed

`dietgpu` was validated on 1 node × 4 DCU and 2 nodes × 4 DCU:

| Path | Guarantee |
|---|---|
| AllGather, AllToAll (pure data movement) | **byte-identical** to native; 16.7M adversarial 32-bit words (NaN, denormal, Inf patterns) → 0 bit errors |
| Integer ReduceScatter, AllReduce | **bit-identical**, including the full 8-rank framed path |
| Float ReduceScatter, AllReduce | the codec changes no bits; results can differ from native only because floating-point addition is not associative |

For float reductions the measured difference was ≈ `4.8e-7` on results of
magnitude ~3 (about 2 ulp), fully explained by summation order. Native RCCL
itself changes float bits when it switches between ring and tree algorithms.

The precise statement is: **the codec and the transport are lossless; a float
reduction is still an ordinary fp add, just with a different association
order.** If you require bit-identical float reductions, keep reductions native
(`p2p`, or `enabled = false`) and compress only AllGather/AllToAll.

---

## 7. Choosing and switching compressors

### 7.1 Where plugins live

There are two layouts. Use whichever matches your setup:

| Layout | Plugin directory | `library_path` in the TOML |
|---|---|---|
| Build tree (development) | `rccl/build-extend/coccl_plugins/` | absolute path to that directory |
| Packaged bundle (`package.sh`) | `<bundle>/plugins/` | `"../plugins"` (relative to `<bundle>/cfg/`) |

`library_path` is resolved relative to the directory of the configuration file
when it is not absolute, so `"../plugins"` keeps a bundle relocatable.

### 7.2 The name rule and the allow-list

- A codec is loaded from `<library_path>/lib<name>.so`.
- Only names listed in `compressor_plugins.compressors` are loaded.
- Listing a codec that is missing, or whose ABI is not 9, fails communicator
  initialisation with a clear `WARN`. A stale config therefore fails fast
  instead of silently running native.

### 7.3 Install an external compressor (example: dietgpu)

1. Build it (step 3.4) — you get `libdietgpu.so`.
2. Copy it to the plugin directory (step 3.5).
3. Add `dietgpu` to the allow-list:

   ```toml
   [compressor_plugins]
   compressors = ["dietgpu"]
   library_path = "/abs/path/to/rccl/build-extend/coccl_plugins"
   ```

4. Bind it to a collective (next section).

### 7.4 Bind a compressor to a collective and scope

Every collective has an optional size gate and up to three scopes:

| Scope | Used by |
|---|---|
| `default` | flat/oneshot algorithms, and multi-node communicators with one rank per node |
| `intra` | the intra-node leg of hierarchical algorithms (twoshot, tripleshot) |
| `inter` | the inter-node leg of hierarchical algorithms |

Hierarchical algorithms need `nNodes > 1`, `localRanks > 1`, and a uniform number
of ranks per node. If those conditions do not hold, the call falls back to
flat/oneshot, which reads `default` — so **for multi-node deployments configure
`default` as well as `intra`/`inter`**.

```toml
[normal.all_gather]
threshold_bytes = 268435456          # below/equal this size: native

[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.default.config]
probBits = 10

[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.intra.config]
probBits = 10

[normal.all_gather.inter]
compressor = "dietgpu"
[normal.all_gather.inter.config]
probBits = 10
```

Codec-specific options go under `.config` and are passed to the plugin
unchanged; unknown keys are rejected by the plugin.

### 7.5 Common switch recipes

**Use a different codec for one collective** (here AllReduce uses the
zero-compression framed pass-through instead of `dietgpu`):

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

**Disable compression for one scope** (e.g. keep the intra-node leg native):

```toml
[normal.reduce_scatter.intra]
enabled = false
```

**Compress everything for a correctness test:** set every `threshold_bytes = 0`
(and `[runtime].compression_threshold_bytes = 0`). `0` is not a production
setting — it forces compression on every call.

### 7.6 Compressors shipped with this project

| Name | Lossless | Where it comes from | Notes |
|---|---|---|---|
| `dietgpu` | **yes, bytewise** | `coccl-codecs-dcu` | recommended; AG/A2A and integer reductions bit-identical; float reductions differ only by summation order |
| `p2p` | yes, no compression | in-tree (`build-extend/coccl_plugins/libp2p.so`) | framed pass-through; cheaper than a real codec on AllReduce |
| `raw` | yes, pass-through | in-tree (`libraw.so`) | reference/test fixture |
| `sdp4bit` | **no, lossy** | `coccl-codecs-dcu` | experimental; do not use for training |

To write your own codec, see [`docs/compressor-abi.md`](docs/compressor-abi.md)
and the public headers in `src/coccl-extend/include/compressor_plugin/`. A plugin
is a `lib<name>.so` that exports `cocclGetCompressorPlugin` and implements
compressor ABI 9.

---

## 8. Configuration file explained

COCCL reads exactly one TOML file. Everything is optional except the parts your
selected codecs need. Start from a file in [`configs/`](configs/) and edit it.

```toml
[runtime]
mode = "normal"                        # normal | training
compression_threshold_bytes = 0        # global default; 0 = compress everything

[autotune]
enabled = false                        # pin algorithms for reproducible runs
all_gather_algorithm = "oneshot"       # auto | oneshot | twoshot
reduce_scatter_algorithm = "oneshot"
all_reduce_algorithm = "oneshot"       # auto | oneshot | twoshot | tripleshot

[pipeline]
depth = 1                              # in-flight slices; 1 is the safe default

[compressor_plugins]
compressors = ["dietgpu"]              # allow-list; each NAME needs libNAME.so
library_path = "../plugins"            # relative to this file, or absolute

[normal.all_gather]
threshold_bytes = 0                    # per-collective override of the global gate
[normal.all_gather.default]
compressor = "dietgpu"
```

| Section | Purpose |
|---|---|
| `[runtime]` | `mode` and the global size gate |
| `[autotune]` | which algorithm is used for each collective |
| `[pipeline]` | how many slices are in flight |
| `[buffer]` | workspace allocator: `backend`, `window_bytes`, VMM tuning |
| `[compressor_plugins]` | codec allow-list and plugin directory |
| `[normal.<op>]` | per-collective policy; `<op>` is `all_gather`, `reduce_scatter`, `all_reduce`, `all_to_all`, `sendrecv` |
| `[training]` | policies used when `mode = "training"` |

### Threshold gate

```text
if (bytes <= threshold_bytes) -> native RCCL
else                          -> compressed path
```

`threshold_bytes` is the **largest size that is still not compressed**, not the
smallest compressed size. The byte count used by the gate is:

| Collective | `bytes` |
|---|---|
| AllGather | `size_per_rank × nRanks` |
| ReduceScatter | `size_per_rank × nRanks` |
| AllToAll | `size_per_peer × nRanks` |
| AllReduce | the reduction size in bytes (not scaled by ranks) |

Per-collective `threshold_bytes` overrides `[runtime].compression_threshold_bytes`.
The shipped values were calibrated on 8 ranks (2 nodes × 4 DCU); re-measure
them for other rank counts.

### Native fallback messages

When a call stays native, the runtime logs once per
`(communicator, operation, reason)`:

```text
COCCL native fallback comm=0x... op=N reason=<reason>[: detail]
```

| Reason | Meaning | Action |
|---|---|---|
| `threshold` | size did not exceed `threshold_bytes` | expected; set `0` to force |
| `auto-threshold` | the experimental cost model declined | use fixed thresholds |
| `unsupported-shape` | alignment/divisibility/layout unsupported | adjust the call or accept native |
| `unsupported-datatype` | no codec claims this dtype | expected for unsupported dtypes |
| `unavailable-algorithm` | no algorithm candidate | add the missing `default` scope; check uniform ranks per node |
| `plugin-rejected` | the codec refused this call | the whole call runs native; upgrade the plugin |
| `algorithm-selection` | selector fell back | inspect `[autotune]` and pinned algorithms |

---

## 9. Environment variables

### COCCL

| Variable | Values | Default | Purpose |
|---|---|---|---|
| `COCCL_ENABLE` | `0`, `1` | off | master switch; only the literal `1` enables |
| `COCCL_CONFIG_FILE` | path | — | TOML config; required when enabled |
| `COCCL_BUFFER_BACKEND` | `legacy`, `vmm`, `auto`, `eager` | `legacy` | workspace allocator; overrides `[buffer].backend`. `vmm` is validated but can be slower; `legacy` is the safe choice |
| `COCCL_PIPELINE_TRACE` | `0`, non-zero | off | log host-side per-stage timing |
| `COCCL_STAGE_GPU_TIME` | `0`, non-zero | off | log per-stage GPU time |
| `COCCL_P6_FULL_SCRATCH` | `1` | off | roll back to the full-workspace decode (much higher memory); debugging only |
| `COCCL_AG_TWOSHOT` | `1` | off | legacy compatibility: treat as an explicit twoshot request |
| `COCCL_AG_TWOSHOT_LEGS` | `inter`, `intra` | empty | **diagnostic only** — runs one leg; results are incomplete |
| `COCCL_RS_TWOSHOT_LEGS` | `inter`, `intra` | empty | **diagnostic only** — results are incomplete |
| `COCCL_AR_FLAT_AG` | `1` | off | A/B diagnostic for tripleshot AllReduce |

Do **not** set the diagnostic variables in production. There is **no**
`COCCL_PLUGIN_PATH`; the plugin directory comes only from
`compressor_plugins.library_path`.

### RCCL variables that affect COCCL

| Variable | Why it matters |
|---|---|
| `NCCL_NCHANNELS_PER_PEER` | **must be identical on every node**, or cross-node setup can stall/truncate; reference profiles also use `8` |
| `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` | network interface selection; cluster-specific, must match the nodes you actually run on |
| `NCCL_DEBUG`, `NCCL_DEBUG_SUBSYS` | `INFO` is useful when a communicator fails to initialise |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | recommended on DCU; RCCL warns at startup without it |

---

## 10. Package and deploy

For production you normally do not ship a source tree. `scripts/package.sh`
assembles a relocatable directory:

```bash
./rccl-coccl-dcu/scripts/package.sh rccl /opt/coccl \
    coccl-codecs-dcu/build/libdietgpu.so
```

Layout:

```
/opt/coccl/
├── lib/            librccl.so* (patched RCCL)
├── plugins/        libraw.so, libp2p.so, libdietgpu.so
├── cfg/            reference TOMLs (library_path = "../plugins")
├── check.sh        self-check: ./check.sh /opt/coccl
├── env.sh          source this to set LD_LIBRARY_PATH and defaults
├── LICENSE
└── NOTICE
```

Deploy by copying the whole directory to every node (same content, same paths),
then:

```bash
source /opt/coccl/env.sh
export COCCL_CONFIG_FILE=/opt/coccl/cfg/2n8r-lossless.toml
./check.sh /opt/coccl        # COCCL_CHECK: PASS
```

`env.sh` sets `LD_LIBRARY_PATH`, `COCCL_ENABLE=1`,
`COCCL_CONFIG_FILE` (default `2n8r-lossless.toml`), `HSA_FORCE_FINE_GRAIN_PCIE=1`,
and `NCCL_NCHANNELS_PER_PEER=8`. Export different values before sourcing to
override them.

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Application still uses native RCCL / no `COCCL` log lines | `COCCL_ENABLE` not `1`, config not found, or `LD_LIBRARY_PATH` does not contain the built `librccl.so` | export the two variables; `ldd your_app \| grep rccl` should show the build tree or bundle path |
| `failed to open compressor .../libdietgpu.so` | codec not copied, wrong name, or wrong `library_path` | copy `libdietgpu.so` into the plugin dir; remember `library_path` is relative to the TOML file |
| `ncclCommInitRank -> unhandled system error` right after a plugin warning | config lists a codec that cannot be loaded | install it or remove it from `compressors` (run with `NCCL_DEBUG=INFO` to see the first warning) |
| `prepare.sh`: `RCCL version is X, this release targets 2.22.3` | wrong base branch | clone `r-coccl-2.22.3` |
| `prepare.sh`: `RCCL HEAD is ..., recorded base is 75036cd` | wrong commit or dirty tree | check out `75036cd`; do not patch a modified tree |
| `make` fails with missing `hipcc`/HIP headers | DTK not in `PATH` | source the DTK environment script |
| Cross-node run hangs at communicator init | `NCCL_NCHANNELS_PER_PEER` differs, `rsh.sh` path is relative, or nodes differ in lib/plugins/config | make all four identical; use an absolute `rsh.sh` |
| Compression works but is slower | single node, small messages, or thresholds not calibrated | single-node has no bandwidth to save; raise `threshold_bytes`; re-calibrate per topology |
| `dlopen`/ABI warning for a plugin | plugin built against ABI ≠ 9 or another toolchain | rebuild the codec against this runtime (`COCCL_ROOT`) |
| Very large job fails to reserve memory | DCU driver caps per-process virtual reservations (~2 GiB on this stack) | reduce buffer sizes / rank count per process, see §12 |

Useful first commands when something is wrong:

```bash
NCCL_DEBUG=WARN COCCL_ENABLE=1 COCCL_CONFIG_FILE=... ./your_app 2>&1 | grep -i coccl
ldd ./your_app | grep rccl
./scripts/check.sh /path/to/rccl-or-bundle
```

---

## 12. Compatibility and validation status

| Component | Version |
|---|---|
| RCCL base | Hygon `custom-rccl`, branch `r-coccl-2.22.3`, commit `75036cd` (AMD RCCL 2.22.3 + DTK patches) |
| DTK | 26.04 |
| ROCm / HIP | 6.3.x |
| GPU arch | gfx936 |
| Compressor plugin ABI | **9** |
| Validated topology | 1 node × 4 DCU; 2 nodes × 4 DCU (uniform ranks per node) |

> Status: early public release. The lossless path (`dietgpu`, `p2p`) is
> production-shaped for 2 nodes × 4 DCU; larger scales are supported by the
> code but have not been measured here.

Notes for scales larger than the validated topology:

- Hierarchical algorithms require a **uniform** number of ranks per node.
  Mixed layouts still run, but fall back to native/flat and lose compression.
- Pipeline temporary memory grows with `frameStride × ringFrames × nRanks`;
  large jobs may need a larger `[buffer].window_bytes`.
- The DCU driver currently caps cumulative per-process virtual reservations at
  ~2 GiB; very large messages can fail to reserve regardless of configuration.
- Re-calibrate `threshold_bytes` after changing the rank count.

---

## 13. Repository layout and further reading

```
patches/            RCCL integration patch (+ how it was generated)
src/coccl-extend/   COCCL runtime and public plugin SDK (ABI 9)
scripts/            prepare.sh, build.sh, check.sh, smoke.sh, package.sh
configs/            reference TOMLs (1n4r native, 1n4r forced, 2n8r deploy/forced)
docs/               ARCHITECTURE, BUILDING, CONFIGURATION, CORRECTNESS, ABI
examples/           env.sh, hostfile example, Slurm template
tests/              agbit.c, rsdump.c (bitwise comparison helpers)
BASE                exact RCCL base commit and target versions
```

| Document | Contents |
|---|---|
| [`docs/BUILDING.md`](docs/BUILDING.md) | detailed build notes and artifact description |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | full configuration schema |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | layers, pipeline, buffer manager |
| [`docs/CORRECTNESS.md`](docs/CORRECTNESS.md) | validation methodology and measured numbers |
| [`docs/compressor-abi.md`](docs/compressor-abi.md) | how to write a compressor plugin |

Codec sources and their build instructions are in the companion repository
`coccl-codecs-dcu`.

---

## 14. License

BSD-3-Clause. This work is derived from NVIDIA COCCL and AMD RCCL; see
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for the original copyrights and the
list of modifications. External codecs (`coccl-codecs-dcu`) are licensed
separately.

---

## Roadmap

- **v0.2** — _to be filled in._
