# calibrate — per-machine profile calibration

`calibrate` measures the real library on the machine in front of you and writes
COCCL profiles tuned to it. Compression speedup depends on node count, ranks
per node, HCA bandwidth, codec build and message size, so the thresholds in
`configs/` are one machine's measurements, not universal constants.

## What it is, and is not

- It **is** an ordinary user program. It includes `rccl/rccl.h` and calls
  `ncclAllGather`, `ncclReduceScatter`, `ncclAllToAll`, `ncclAllReduce` — the
  same path Megatron takes. COCCL intercepts those calls and applies the
  profile it was started with, so every number is the real library, real
  plugins, real dispatch.
- It is **not** compiled into `librccl`, does not include internal headers,
  and does not link internal symbols. It only needs `librccl.so` and the codec
  plugins at run time.
- There is **no pure analytic mode**: a profile without any measurement is not
  produced. It measures a few probe sizes and interpolates the cost curve
  between them (see *What gets swept, and what gets computed*), so every
  profile is backed by runs on this machine. (The library's experimental
  `threshold_bytes = "auto"` cost model is not used here.)

## Before you start

- Build the library and at least one codec first from this repository with
  `make new` (or `./scripts/build.sh` / `./scripts/build-codecs.sh`). The
  staged runtime lives in `build/lib` and codecs in `build/plugins`.
- `make calibrate` builds only the microbenchmark; it links `-lrccl` against
  `build/lib` with an rpath. Because the DTK environment's `LD_LIBRARY_PATH`
  takes precedence over RUNPATH, `scripts/calibrate.sh` (and
  `make calibrate-run`) prepends `build/lib` and `build/plugins`; when running
  the binary directly, `source build/env.sh` first. The plugins are loaded from
  the value of `[sweep] library_path` (default `build/plugins`).
- `mpirun` (or `srun`), `hipcc` and an MPI install are required for the
  calibration run; they are not linked into the library.

## Quick start

```sh
make new                                # runtime + codecs staged in build/
cp tools/calibrate/sweep.toml.example tools/calibrate/sweep.toml
$EDITOR tools/calibrate/sweep.toml     # usually: nodes, ranks, hostfile (multi-node)
make calibrate-run SWEEP=tools/calibrate/sweep.toml
# -> configs/calibrated-<host>-<case>.toml
```

`make calibrate` alone only builds the microbenchmark. `--dry-run` prints
every launcher command without executing. `--results-dir` moves the run tree;
on a cluster without a shared home, keep it and the binary on a shared path
(or mirror them with `[sweep] sync_cmd`).

A minimal plan is just:

```toml
[[case]]
nodes = 2
ranks_per_node = 4
hostfile = "/path/to/hostfile"
```

The case is named `2n4r` automatically (duplicates get `_1`, `_2`), and the
compressors installed in `library_path` are detected automatically. Add
`compressors = ["dietgpu"]` to pin the list.

## The basics

| term | meaning |
|---|---|
| `native` | COCCL disabled (`COCCL_ENABLE=0`). Always measured as the baseline; never list it. |
| `dietgpu` | lossless float codec. AllGather/AllToAll bit-identical to native; reductions differ only by fp summation order. |
| `p2p` | pass-through codec: framed pipeline with no compression. Useful to measure the framing overhead itself. |
| `sdp4bit` | experimental, lossy 4-bit codec. Measured with `lossy_tol`, not bit-exact. |
| `compressors` | the codecs you want compared for this case. Omit it to auto-detect the plugins installed in `library_path` (lossy `sdp4bit` is only picked up when listed explicitly). |
| `library_path` | directory containing `libdietgpu.so` etc.; relative paths are resolved from the repository root. |
| `depth` | `[pipeline] depth`: number of in-flight slices, 1 = serial, 2 = two stages overlap. Integer 1–16, or a list. Each listed depth is measured; the winner is written into the profile. |
| `allgather`, `reducescatter`, `alltoall`, `allreduce` | the four collectives measured; `primitives` selects a subset. |
| `oneshot` / `twoshot` / `tripleshot` | how many passes the collective algorithm makes: `oneshot` is a single exchange, `twoshot` is reduce-scatter then all-gather, `tripleshot` is AllReduce-only. |
| `algorithms` | AllGather/ReduceScatter method: `oneshot` or `twoshot`. AllReduce has its own `ar_algorithm` (`oneshot`, `twoshot`, `tripleshot`). |
| `bitwise_variants` | variants whose AllGather/AllToAll output must be bit-identical to native. Membership also picks the oracle: bit-exact for listed variants, relative error for the rest. |

## Plan reference

Everything is optional except that a plan needs at least one `[[case]]`.
Defaults:

### `[sweep]` (global; may be omitted entirely)

| key | default | meaning |
|---|---|---|
| `sizes` | `"8M,16M,32M,64M,128M,256M,512M"` | per-rank message ladder that is evaluated and reported (K/M/G binary) |
| `probe_sizes` | 3 points of `sizes` | sizes actually measured; the rest of the ladder is interpolated per variant (see below). Set equal to `sizes` for an exhaustive scan |
| `primitives` | all four | `allgather,reducescatter,alltoall,allreduce` |
| `warmup` | `3` | untimed calls per cell |
| `iters` | `10` | timed calls per cell |
| `repeats` | `1` | interleaved rounds; analyzer takes the median |
| `margin` | `1.02` | required speedup to call a size a win |
| `library_path` | `"build/plugins"` | resolved against the repo root; profiles get a path relative to `configs/` (so `../build/plugins` for the staged build). Set it to `"plugins"` when calibrating a package bundle laid out at the repo root. |
| `calibrate_binary` | `tools/calibrate/calibrate` | microbenchmark path; point it at a mirror when nodes do not share the repo |
| `sync_cmd` | `""` | shell command run before every launch (e.g. rsync the binary + run tree to the other nodes) |
| `depth` | `[1]` | pipeline depths compared for every case; the measured winner is baked into that case's profile. `[case].depth` overrides it |
| `bitwise_variants` | `["native","dietgpu","p2p"]` | variants checked bit-exactly on AG/A2A |
| `lossy_tol` | `0.5` | relative-error tolerance for other variants |
| `algorithms` | `["oneshot","twoshot"]` | AG/RS algorithm axis; every value is measured |
| `ar_algorithm` | `["oneshot","twoshot","tripleshot"]` | AllReduce algorithm axis; same, a list is measured |
| `run_timeout` | `900` | seconds before the whole launcher process group is killed |
| `mpi` | `"mpirun"` | launcher; set `"srun"` for Slurm (uses `-n`/`--ntasks-per-node`, no hostfile, env inherited) |
| `mpi_flags` | `[]` | e.g. `["--allow-run-as-root","--bind-to","none"]` |
| `forward_env` | `LD_LIBRARY_PATH`, `NCCL_*`, `HIP_VISIBLE_DEVICES` | forwarded with `-x` when set |

### `[[case]]`

| key | default | meaning |
|---|---|---|
| `name` | `<nodes>n<ranks>r` | used in the profile file name; duplicates become `_1`, `_2`, … |
| `nodes` | `1` | number of nodes |
| `ranks_per_node` | `4` | processes per node (= HCUs per node here) |
| `hostfile` | `""` | MPI hostfile (one node per line with `slots=`); required when `nodes > 1` with mpirun, unused for one node or `srun` |
| `compressors` | auto-detect | codecs to compare; native is added automatically; lossy codecs must be listed |
| `algorithms` | global value | AG/RS algorithms; each value becomes a variant |
| `ar_algorithm` | global value | AllReduce algorithm |
| `depth` | global value | integer 1–16, or a list of depths to compare |
| `sizes` / `probe_sizes` / `primitives` | global values | per-case override |

A multi-node hostfile lists one node per line with the slots mpirun may use:

```text
node-a slots=4
node-b slots=4
```

Accepted algorithm values are validated: `oneshot|twoshot` for AllGather and
ReduceScatter, `oneshot|twoshot|tripleshot` for AllReduce. `auto` is not used
because calibration replaces it.

`algorithms` and `ar_algorithm` are axes, not single settings: the runner
covers every value of both for every compressor, one mpirun per pairing. The
two axes are independent (the AG/RS shot only affects AllGather/ReduceScatter,
the AllReduce shot only affects AllReduce), so the defaults cover every shot
with `max(2, 3) = 3` runs per compressor, not their product. To save time, pin
a single value in either list.

`probe_sizes` (default: smallest, middle and largest of `sizes`) are the only
sizes physically measured; the analyzer interpolates the cost curve per
variant to the rest of the ladder. Use `probe_sizes = sizes` for the
exhaustive scan, or a denser custom list if a curve is known to bend between
two probes (for example around a cache boundary).

Depth can be set globally in `[sweep]` (applies to every case) or per case
(overrides it). `depth = [1, 2]` is a sweep axis: the runner measures the full
variant ladder once per depth, scores each depth's whole profile, and writes
**one** profile per case with the winning depth already in `[pipeline]`. Deeper
is not automatically better: every extra in-flight slice costs workspace
memory, and the fused wave-exchange path only exists for depth 1, so depth > 1
pays extra slice copies. Start with `[1, 2]`; add 4 only if 2 clearly wins. The
library accepts 1–16 and silently maps out-of-range values back to 1; `"auto"`
depth is experimental and is rejected here.

## What gets swept, and what gets computed

COCCL configuration is process-local and read once (`cocclConfigInitialize`
runs at most once per process), so each configuration needs its own `mpirun`:

1. **Outer — one `mpirun` per (depth × variant).** For each case and depth the
   runner generates a candidate profile with thresholds at 0 and launches a
   fresh process group: native, then each compressor × algorithm combination.
   The AllGather/ReduceScatter shot and the AllReduce shot are independent
   settings; pairing the two axes covers every shot of both with
   `max(#ag, #ar)` launches instead of their full product (`2 × 3 → 3`, not 6).
   Depth is part of that process-local profile, so it is its own axis.
2. **Inner — inside one process.** All primitives at the `probe_sizes` (three
   points of the ladder by default), warmup/iterations and repeats. Timing
   uses HIP events; correctness uses a deterministic hash-based float pattern
   that the host reproduces at sampled indices. Lossless variants are
   bit-exact on AllGather/AllToAll; reductions are checked by relative error
   (fp summation order is not bit-stable).
3. **Computed — the rest of the ladder.** Measured time is linear in bytes
   once the bandwidth-bound regime is reached, so the analyzer fits a
   piecewise-linear model per (variant, primitive) through the measured points
   and evaluates every size of `sizes` from it. On the 2-node × 4-rank HCU
   cluster the profile chosen this way kept 99.8% of the exhaustive scan's
   delivered speedup on average and 98.3% in the worst cell. This is the same
   trade the NVIDIA COCCL autotuner makes: measure the codec/cost curve on a
   few points, compute the rest. If you want every cell measured anyway, set
   `probe_sizes = sizes`.

## Outputs

```
calibrate-results/<timestamp>/<case>/
  <variant>-d<N>-r<M>.log   raw run log
  <variant>-d<N>.toml       candidate profile (threshold 0)
  results.csv               depth × variant × primitive × size
  summary.txt               depth comparison + chosen compressor/threshold
configs/calibrated-<host>-<case>.toml
```

One profile per case; the measured-best depth is already written into it.
Profiles never overwrite the hand-maintained `configs/*.toml`. `results.csv`
holds the measured probe rows; the interpolated sizes appear only in the
profile and summary.

`summary.txt` starts with the depth comparison, then lists per primitive the
chosen variant, the size range where it wins, the derived threshold, and every
variant that was excluded (with the reason).

## Using the profile

The result is an ordinary COCCL profile. Point the application at it:

```sh
COCCL_ENABLE=1 COCCL_CONFIG_FILE=$PWD/configs/calibrated-<host>-<case>.toml \
  your_application ...
```

Use it with the same rank count and topology it was measured on: thresholds are
byte counts derived from `nranks`, so a different rank count needs a new run.

## Automatic selection

For each primitive the analyzer:

- discards any variant that failed to launch, produced no rows, or is
  incomplete across the size ladder (a combination that crashed at one size is
  not "the best" at another);
- discards cells whose correctness check failed (`ok = 0`);
- requires the win to be contiguous from some size upward and above `margin`;
- picks the highest median speedup, derives the threshold, and carries that
  variant's compressor and algorithm into the profile.

Depth is selected after that: each depth's finished profile is scored by the
geometric mean of the speedup it would actually deliver across primitive × size
(native below the threshold), and the best depth wins. A gain of 0.5% or less
over a shallower depth counts as a tie and goes to the shallower one, because
it costs less workspace memory.

A failed non-native variant never aborts the run. A depth whose native run
failed is dropped (no baseline), and the run only fails if no depth is left.
Exclusions are listed in the summary and in the profile's provenance header.

## Threshold semantics

The library gate is `bytes <= threshold -> native`. The analyzer therefore
reports the **last losing size**, not the first winning size:

- AllGather/ReduceScatter/AllToAll: `threshold = size_per_rank × nranks`.
- AllReduce: `threshold = size` (not scaled).

Example: 8 ranks, AllGather wins at 128 MiB/rank and 512 MiB/rank and loses at
32 MiB/rank → threshold `32 MiB × 8 = 256 MiB`. If the smallest ladder size
already wins, the profile gets 0 (compress everything) and the summary says
so. Keep the top of the ladder at or above the largest message your workload
sends.

## Cost and limitations

One mpirun per (case × depth × variant × repeat), plus a few seconds of
initialization. The defaults cover every shot with 3 variants per compressor
plus native, and measure 3 of the 7 ladder sizes in each run; extra depths,
compressors and probes multiply that. On a noisy machine set `repeats = 2`;
use larger `iters` for small messages. For scale, the default 2-node × 4-rank
calibration (3 codecs, 2 depths, all four primitives) took 9m10s with the
legacy buffer backend and 4m40s with VMM (6m55s on average) on the HCU
cluster. The exhaustive scan (`probe_sizes = sizes`) took 23m26s and 9m33s
for the same two backends, 2.4× longer on average.

The cluster must be idle — another tenant or a second mpirun invalidates the
numbers; the runner does not probe for that. All nodes must see the repository
at the same path (shared filesystem) or the binary, candidate profiles and
plugins must be mirrored. `NCCL_NCHANNELS_PER_PEER` must match on all nodes.
A codec whose plugin fails to load makes COCCL fall back to native for that
process; such a variant simply loses and is not selected.
