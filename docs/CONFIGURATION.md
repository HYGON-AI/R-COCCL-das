# Configuration reference

COCCL reads one TOML file. It is enabled only when `COCCL_ENABLE=1`; without a
valid `COCCL_CONFIG_FILE` the extension stays off and RCCL runs native. All
ranks on all nodes must use the same file content.

## Top-level sections

| Section | Purpose |
|---|---|
| `[runtime]` | mode and the global compression threshold |
| `[autotune]` | algorithm selection per collective |
| `[pipeline]` | slice pipeline depth and ring buffering |
| `[buffer]` | workspace backend and VMM tuning |
| `[compressor_plugins]` | codec allow-list and plugin directory |
| `[normal.<op>]` | policies for ordinary collectives |
| `[training]` | policies when `mode = "training"` (classifier-driven) |

### `[runtime]`

| Key | Values | Default | Meaning |
|---|---|---|---|
| `mode` | `"normal"`, `"training"` | `normal` | `training` requires the `[training]` section |
| `compression_threshold_bytes` | integer | `0` | global default threshold |

### `[autotune]`

| Key | Values | Default |
|---|---|---|
| `enabled` | bool | `true` |
| `all_gather_algorithm` | `auto`, `oneshot`, `twoshot` | `auto` |
| `reduce_scatter_algorithm` | `auto`, `oneshot`, `twoshot` | `auto` |
| `all_reduce_algorithm` | `auto`, `oneshot`, `twoshot`, `tripleshot` | `auto` |
| `profile_min_bytes`, `profile_max_bytes` | integer | build default |
| `warmup`, `iterations` | integer | build default |

Reference profiles set `enabled = false` and pin the algorithms; the measured
values in `configs/` were taken that way.

### `[pipeline]`

| Key | Values | Default |
|---|---|---|
| `depth` | `"auto"` or 1–16 | build default |
| `batch_enabled` | bool | build default |
| `frame_ring_waves` | 0–16 | 0 |

`depth` is the number of in-flight slices. Pinned hierarchical algorithms clamp
it to 1.

### `[buffer]`

| Key | Meaning |
|---|---|
| `backend` | `legacy`, `eager`, `vmm`, `auto` |
| `pool_limit_bytes` | upper bound for pooled workspace |
| `legacy_block_bytes` | block size for the legacy backend |
| `physical_chunk_bytes`, `map_chunk_bytes` | VMM mapping granularity |
| `retention_high_bytes`, `retention_target_bytes` | VMM retention policy |
| `window_bytes` | process-level VA window size; `0` disables the window |

`COCCL_BUFFER_BACKEND` overrides `backend`. The default `legacy` backend is the
recommended choice; `vmm` is functional but experimental (its retained-address
reclaim tradeoff was not accepted for production). VMM memory is never
registered with `ncclCommRegister`.

### `[compressor_plugins]`

```toml
[compressor_plugins]
compressors = ["dietgpu", "p2p"]     # allow-list
library_path = "../plugins"          # resolved relative to this file
```

A codec is loaded from `<library_path>/lib<name>.so`. Listing a codec that is
not present, or that reports an ABI other than 9, fails communicator
initialisation. `library_path` may be omitted only when the allow-list is
empty.

## Collective policies

Supported keys under `[normal]`: `all_gather`, `reduce_scatter`, `all_reduce`,
`all_to_all`, `sendrecv`.

Each collective has an optional `threshold_bytes` and up to three scopes:

```toml
[normal.all_gather]
threshold_bytes = 268435456

[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.default.config]
probBits = 10

[normal.all_gather.intra]
compressor = "dietgpu"

[normal.all_gather.inter]
compressor = "dietgpu"
```

| Scope | Used by |
|---|---|
| `default` | flat/oneshot algorithms and the multi-node one-rank-per-node fallback |
| `intra` | intra-node leg of twoshot/tripleshot |
| `inter` | inter-node leg of twoshot/tripleshot |

A scope may be disabled instead of given a codec:

```toml
[normal.reduce_scatter.intra]
enabled = false
```

Remaining keys:

| Key | Meaning |
|---|---|
| `enabled` | `false` disables compression for that scope |
| `compressor` | codec name; must appear in `compressor_plugins.compressors` |
| `config` | codec-specific parameters, passed through to the plugin |

`sendrecv` supports only the `default` scope.

## Thresholds

```text
if (bytes <= threshold_bytes) -> native RCCL
else                          -> compressed path
```

`threshold_bytes` is the **largest size that is not compressed**, not the
smallest compressed size. The byte count seeing the gate is:

| Collective | Gate input |
|---|---|
| AllGather | `size_per_rank × nRanks` |
| ReduceScatter | `size_per_rank × nRanks` |
| AllToAll | `size_per_peer × nRanks` |
| AllReduce | the reduction size in bytes (not scaled) |

`[runtime].compression_threshold_bytes` is the default; a per-collective value
overrides it. Thresholds are topology-specific: the shipped values were
measured on 8 ranks and must be re-calibrated for other rank counts.

To measure thresholds on the machine in front of you, build the runtime with
`make new`, then run `make calibrate-run SWEEP=tools/calibrate/sweep.toml`
(plan example in `tools/calibrate/sweep.toml.example`). Calibration measures
the built library with the plugins in `build/plugins` (override with
`[sweep] library_path`) and writes `configs/calibrated-<host>-<case>.toml`.

## Environment variables

| Variable | Values | Default | Purpose |
|---|---|---|---|
| `COCCL_ENABLE` | `0`, `1` | off | master switch; only the literal `1` enables |
| `COCCL_CONFIG_FILE` | path | — | TOML file; required when enabled |
| `COCCL_BUFFER_BACKEND` | `legacy`, `vmm`, `auto`, `eager` | `legacy` | overrides `[buffer].backend` |
| `COCCL_PIPELINE_TRACE` | `0`, non-zero | off | host-side per-stage timing |
| `COCCL_STAGE_GPU_TIME` | `0`, non-zero | off | per-stage GPU timing |
| `COCCL_P6_FULL_SCRATCH` | `1` | off | rollback to the full-workspace decode (higher memory) |
| `COCCL_AG_TWOSHOT` | `1` | off | compatibility: explicit twoshot request |
| `COCCL_AG_TWOSHOT_LEGS` | `inter`, `intra` | empty | diagnostic only; result is incomplete |
| `COCCL_RS_TWOSHOT_LEGS` | `inter`, `intra` | empty | diagnostic only; result is incomplete |
| `COCCL_AR_FLAT_AG` | `1` | off | A/B diagnostic for tripleshot AllReduce |

There is **no** `COCCL_PLUGIN_PATH` variable; the plugin directory comes only
from `compressor_plugins.library_path`.

RCCL variables that must match across nodes:

| Variable | Why |
|---|---|
| `NCCL_NCHANNELS_PER_PEER` | a mismatch can stall or truncate cross-node setup |
| `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` | network selection; cluster-specific |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | recommended on DCU |

## Minimal forced configuration

```toml
[runtime]
mode = "normal"
compression_threshold_bytes = 0

[autotune]
enabled = false
all_gather_algorithm = "oneshot"
reduce_scatter_algorithm = "oneshot"
all_reduce_algorithm = "oneshot"

[pipeline]
depth = 1

[compressor_plugins]
compressors = ["dietgpu"]
library_path = "../plugins"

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

## Fallback warnings

Every native fallback is logged once per `(communicator, operation, reason)`:

```text
COCCL native fallback comm=0x... op=N reason=<reason>[: detail]
```

| Reason | Meaning | Action |
|---|---|---|
| `threshold` | size did not exceed `threshold_bytes` | expected; set `0` to force |
| `auto-threshold` | cost model declined | use fixed thresholds |
| `unsupported-shape` | alignment/layout not supported | adjust call or accept native |
| `unsupported-datatype` | no codec claims this dtype | expected, e.g. dtype without codec support |
| `unavailable-algorithm` | no candidate algorithm | add the missing `default` scope; check uniform ranks per node |
| `plugin-rejected` | the codec refused the call | the whole call runs native |
| `algorithm-selection` | selector fell back | inspect `[autotune]` and pinned algorithms |
