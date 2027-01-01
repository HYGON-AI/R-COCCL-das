# R-COCCL-das

**Lossless collective-communication compression for RCCL 2.22.3 on Hygon HCU (gfx936).**
[简体中文](README.zh-CN.md)

This is the runtime half of COCCL: it patches an RCCL 2.22.3 source tree,
compiles a compression runtime into `librccl.so`, and loads compressor plugins
with `dlopen`. Applications keep calling the standard `nccl*` API — no code
changes, no `LD_PRELOAD`.

The real codecs live in the companion repository **`coccl-codecs-dcu`**
(`dietgpu`, lossless and recommended; `sdp4bit`, lossy and experimental). The
runtime also ships two zero-compression pass-through plugins (`raw`, `p2p`).
You need both repositories for useful compression.

```
R-COCCL-das (this repo)                    coccl-codecs-dcu
  patches RCCL + builds librccl.so             builds libdietgpu.so, libsdp4bit.so
  ships libraw.so / libp2p.so      <──────     make new copies them into build/plugins/
  loads lib<name>.so from library_path
```

---

## Requirements

| Component | Requirement |
|---|---|
| Hardware | Hygon HCU, gfx936 |
| Stack | DTK 26.04 (`hipcc`, HIP runtime), CMake ≥ 3.21, C++17, GNU make |
| RCCL source | Hygon `rccl-dtk`, branch `dtk-26.04`, commit `5c890362fee6dedf3a8febc00cc15bbb3a18199e` (RCCL 2.22.3) |
| Optional | MPI (`mpicc`/`mpirun`) for tests and smoke runs |

This repository keeps the historical name `R-COCCL-das` because it distributes
an RCCL integration patch and the COCCL runtime, not an RCCL fork.

The exact patch target is the public `HYGON-AI/rccl-dtk` revision recorded in
[`BASE`](BASE), not just any checkout of RCCL 2.22.3. Clone
`https://github.com/HYGON-AI/rccl-dtk` branch `dtk-26.04` (commit
`5c890362fee6dedf3a8febc00cc15bbb3a18199e`), then set `RCCL_SRC` to its path. See
[third-party source status](THIRD_PARTY_NOTICES.md) for details.

---

## Quick start

Set the two paths in your shell, then use only `make <target>`:

```bash
export RCCL_SRC=/path/to/rccl                 # RCCL 2.22.3 source tree
export CODECS_DIR=/path/to/coccl-codecs-dcu   # optional if cloned next to this repo

make new        # patch RCCL, build librccl + codecs, stage into build/
make check      # ldd, exported symbols, dlopen of every plugin
make tests      # build agbit/rsdump + 12 standard rccl-tests binaries
make smoke      # built-in AllGather smoke on 1n4r (4 ranks)
```

`make new` runs four steps: `prepare` (apply the patch and install
`src/coccl-extend` into `$RCCL_SRC`; safe to re-run), `rccl-build`
(`make new` inside the RCCL tree), `stage`, and `codecs`. The staged result:

```
build/
├── lib/          librccl.so.1.0 + symlinks
├── include/      generated nccl.h, rccl.h, rccl/rccl.h
├── plugins/      libraw.so, libp2p.so, libdietgpu.so, libsdp4bit.so
├── cfg/          reference configs (library_path = "../plugins")
├── env.sh        source build/env.sh to set runtime variables
└── tests/        agbit, rsdump, all_reduce_perf, all_gather_perf, ...
```

Other targets:

| Target | What it does |
|---|---|
| `make new` (default) | prepare + build RCCL + build codecs (if `CODECS_DIR` found) + stage |
| `prepare` / `rccl-build` / `stage` / `codecs` | individual steps of `new` |
| `make tests` | build correctness helpers and standard rccl-tests into `build/tests/` |
| `make probe` | build `coccl_probe` into `build/bin/` for the tuner |
| `make check` | validate `build/lib` and `build/plugins` |
| `make check-compliance` | run the local license and HCU build-output checks |
| `make smoke` | AllGather correctness through the built runtime |
| `make package` | copy `build/{lib,plugins,cfg}` into `dist/coccl` |
| `make calibrate` | build the per-machine calibration tool |
| `make calibrate-run SWEEP=...` | measure and write `configs/calibrated-<host>-<case>.toml` |
| `make clean` | remove `build/`, `dist/`, built helpers |

Variables: `RCCL_SRC`, `CODECS_DIR`, `ARCH` (single GPU target, default `gfx936`;
override e.g. `ARCH=gfx938`; ignores multi-arch `AMDGPU_TARGETS`; aliases
`HIP_ARCH`), `CODECS_TARGETS` (default `all`; set `dietgpu` to skip the ~19 min
`sdp4bit` build), `JOBS`, `BUILD_DIR`, `OUT`, `MPI_HOME` (for `mpicc`/`mpirun`
outside `PATH`), and for smoke `TOPO` (`1n4r`/`2n8r`), `SIZE`, `ITERS`,
`HOSTFILE`, `SMOKE_CFG`.
Do not use `make legacy`: this line is `make new` (the extend runtime) only;
the legacy `coccl*` API is not part of this release.

### Smoke run options

```bash
make smoke                                  # 1n4r, compression forced (needs dietgpu)
SMOKE_CFG=build/cfg/1n4r-native.toml make smoke   # native-only smoke
cp examples/hostfile.example hostfile && $EDITOR hostfile
make smoke TOPO=2n8r                            # 2 nodes x 4 HCU (uses ./hostfile)
```

The smoke uses `build/tests/all_gather_perf` (built automatically) and prints
`COCCL_SMOKE: PASS` when RCCL reports zero out-of-bounds values. When running a
test binary directly, `source build/env.sh` first (or prepend `build/lib` to
`LD_LIBRARY_PATH`): a DTK environment's `LD_LIBRARY_PATH` takes precedence over
the binary's RUNPATH and would otherwise load `/opt/dtk/lib/librccl.so.1`. On a cluster
without a shared filesystem, make sure the build path is identical on every
node; the MPI `rsh.sh` agent, if used, must be an absolute path.

---

## Using compression

In your job environment:

```bash
source /path/to/build/env.sh        # or source /opt/coccl/env.sh after packaging
export COCCL_CONFIG_FILE=/path/to/build/cfg/2n8r-lossless.toml
./your_app
```

Key variables:

| Variable | Meaning |
|---|---|
| `COCCL_ENABLE=1` | master switch (only literal `1` enables) |
| `COCCL_CONFIG_FILE` | TOML policy file; all ranks/nodes must see the same content |
| `COCCL_BUFFER_BACKEND=legacy` | workspace backend; `legacy` is the default and safe choice |
| `NCCL_NCHANNELS_PER_PEER=8` | **must be identical on every node** |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | recommended on HCU |

There is **no** `COCCL_PLUGIN_PATH`. Codecs are loaded from
`[compressor_plugins] library_path` + `lib<name>.so`; a relative `library_path`
is resolved against the TOML file's directory. Only names listed in
`compressors` are loaded. Unknown codec options are rejected.

The shipped profiles:

| Config | Topology | Behavior |
|---|---|---|
| `1n4r-native.toml` | 1 node × 4 HCU | native only (compression does not help intra-node) |
| `1n4r-smoke.toml` | 1 node × 4 HCU | forced compression; correctness verification |
| `2n8r-lossless.toml` | 2 nodes × 4 HCU | fixed thresholds: AG/RS/A2A `dietgpu`, AR `p2p`; lossless |
| `2n8r-lossless-forced.toml` | 2 nodes × 4 HCU | same algorithms, all thresholds 0; verification |

The threshold gate is `bytes <= threshold_bytes -> native`, so a threshold is
the **largest size that is still native**, not the first compressed size. Sizes
for AG/RS/A2A are `size × nRanks`; for AllReduce they are unscaled bytes. The
shipped 2n8r thresholds are one machine's measurements — re-calibrate for your
machine and rank count (see below). The experimental `threshold_bytes = "auto"`
is not used.

For the full schema, scopes (`default`/`intra`/`inter`), buffers and fallback
warnings, see [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md). To write your own
plugin, see [`docs/compressor-abi.md`](docs/compressor-abi.md) (ABI 9).

---

## Lossless guarantee and correctness

With `dietgpu`:

- AllGather and AllToAll (float and integer) are **byte-identical** to native.
- Integer ReduceScatter and AllReduce are **bit-identical**, including the
  multi-node framed path.
- Float ReduceScatter/AllReduce differ from native only in floating-point
  summation order (codec input is reconstructed exactly); measured ≈2 ulp
  (`4.8e-7` on results of magnitude ~3). Native RCCL itself changes float bits
  when its algorithm changes.
- bf16 collectives are bit-identical when plugins are built with bf16 support.
- `p2p` is framed pass-through: lossless by construction, saves no bytes.

`dietgpu` was checked on full 32-bit adversarial patterns (NaNs, denormals,
infinities, every exponent) with zero bit errors. The library's `agbit` helper
does the same check for AllGather:

```bash
source build/env.sh
export COCCL_CONFIG_FILE=$PWD/build/cfg/2n8r-lossless-forced.toml
mpirun -np 8 --hostfile hostfile build/tests/agbit 16777216
```

`rsdump` dumps per-rank ReduceScatter receive buffers for exact integer
comparison (or relative error for float) between native and compressed runs:

```bash
mpirun -np 4 build/tests/rsdump int 33554432 /tmp/rsdump native
mpirun -np 4 build/tests/rsdump int 33554432 /tmp/rsdump compressed
cmp /tmp/rsdump/native.r0 /tmp/rsdump/compressed.r0
```

The standard `*_perf` binaries built by `make tests` use the upstream rccl-tests
sources (12 standard collectives; see `tests/rccl-tests/VENDORED.md`) and are
useful for bandwidth comparisons and `-c 1` data checks.

**Known limitations.** `sdp4bit` is a lossy 4/8-bit quantization codec and is
not part of the lossless path. The intermittent training NaN reported against
earlier releases was a runtime receive-buffer aliasing bug fixed in 0.2.0
(commit `coccl_dcu@55e2690`), but `sdp4bit` remains experimental and lossy.
Compression only helps when inter-node bandwidth dominates: single-node
profiles stay native, and the fixed thresholds should be calibrated per
machine.

---

## Per-machine calibration

Thresholds and algorithm choice depend on nodes, ranks, HCA and codec build.
`tools/calibrate` is an ordinary user program (public `nccl*` API only) that
measures the built runtime and writes a profile:

```bash
make new                      # build runtime + codecs first
cp tools/calibrate/sweep.toml.example tools/calibrate/sweep.toml
$EDITOR tools/calibrate/sweep.toml   # nodes, ranks, hostfile, optional depth/sizes
make calibrate-run SWEEP=tools/calibrate/sweep.toml
# -> configs/calibrated-<host>-<case>.toml
```

The default plugin directory for calibration is `build/plugins`. The runner
measures probe sizes, checks correctness (bit-exact for lossless variants,
relative error for others), and writes one profile per case. See
[`tools/calibrate/README.md`](tools/calibrate/README.md) for every plan field
and for cluster/shared-filesystem notes.

---

## Tuner and probe

`tools/tuner/` is a local incremental policy tuner (pure Python stdlib). It
probes the built runtime through `coccl_probe`, which `make probe` builds into
`build/bin/coccl_probe` after `make new`. See
[`tools/tuner/README.md`](tools/tuner/README.md) for the local DB layout,
environment variables, and the one-shot `--tune --export-toml` workflow.

---

## Package and deploy

```bash
make package OUT=/opt/coccl
/opt/coccl/check.sh /opt/coccl
```

In addition to the runtime, plugins, configs, and helpers, the bundle contains
`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, and `licenses/tomlplusplus.txt`.
Copy the same directory to every node and
`source /opt/coccl/env.sh`. Extra plugin files can be added by copying them
into `plugins/` (or pass them to `scripts/package.sh build /opt/coccl extra.so`).
`examples/slurm-smoke.sbatch` shows a two-node Slurm template using the built
`all_gather_perf` binary.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `prepare.sh: integration patch does not apply` | wrong RCCL tree or base commit; restore a clean `dtk-26.04` checkout (`5c890362fee6dedf3a8febc00cc15bbb3a18199e`) |
| `error: build/... missing; run 'make new' first` | run the build target before tests/check/package |
| `needs plugins: libdietgpu.so` in smoke | set `CODECS_DIR` and rerun `make new`, or use `SMOKE_CFG=build/cfg/1n4r-native.toml` |
| `failed to open compressor .../libNAME.so` | plugin not built/copied or `library_path` wrong; remember it is relative to the TOML file |
| App runs native / no COCCL logs | `COCCL_ENABLE=1` and config set; check `LD_LIBRARY_PATH` (or rpath) finds `build/lib/librccl.so` |
| Cross-node hang at init | `NCCL_NCHANNELS_PER_PEER` differs across nodes, relative `rsh.sh`, or nodes have different lib/plugins/config |
| `undefined symbol: cocclAllReduce...` | code links the old legacy `coccl*` API; use standard `nccl*` API (this release's runtime only hooks the standard API) |
| Compression is slower | single node / small messages / uncalibrated thresholds; run `make calibrate`, raise `threshold_bytes` |
| `dlopen` / ABI mismatch warning | rebuild codecs against this runtime (`COCCL_ROOT`), ABI must be 9 |

Debug commands:

```bash
ldd build/tests/all_gather_perf | grep rccl
NCCL_DEBUG=WARN COCCL_ENABLE=1 COCCL_CONFIG_FILE=... ./your_app 2>&1 | grep -i coccl
make check
```

---

## Repository layout and docs

```
patches/        L1 integration patch against rccl-dtk dtk-26.04 (5c890362)
src/coccl-extend/  L2 runtime (synced from upstream commit bc60861)
configs/        reference TOML profiles
scripts/        prepare / build / stage / check / smoke / package / calibrate / hcu-build-log
tests/          agbit, rsdump + vendored standard rccl-tests subset + check-compliance.sh
tools/          calibrate, probe (coccl_probe), tuner
docs/           ARCHITECTURE.md, CONFIGURATION.md, compressor-abi.md
```

Further reading: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (layers,
algorithms, buffers, version pin), [docs/CONFIGURATION.md](docs/CONFIGURATION.md)
(every TOML key and environment variable),
[docs/compressor-abi.md](docs/compressor-abi.md) (plugin contract),
[patches/README.md](patches/README.md), and the companion repository
`coccl-codecs-dcu`.

## Upstream and license

The COCCL audit comparison uses `https://github.com/hpdps-group/coccl.git`,
branch `coccl_dcu`, commit `03ba23d499f2da29382823b2678091751b9c1437`
(BSD-3-Clause). This is the comparison baseline, not a confirmed source
revision for the imported runtime snapshot (`bc60861` in [BASE](BASE)) or
for the separate RCCL patch base.

Modified by Hygon Information Technology Co., Ltd. See [`NOTICE`](NOTICE)
for the recorded original contribution. BSD-3-Clause applies to this repository;
vendored components retain their own terms. See [`LICENSE`](LICENSE), the
unchanged [upstream `LICENSE.txt`](LICENSE.txt), and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for provenance and license
files. If redistributing a bundle with external plugins, include the applicable
licenses and notices for those exact plugin builds. See the
[release checklist](docs/RELEASING.md).
