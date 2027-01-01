# COCCL Tuner — Quickstart & Phase 4.1 Notes

Local incremental basis tuner for COCCL compression policies (pure Python stdlib
for DB/search; GPU probe uses `tools/probe/coccl_probe` via `mpirun`).

Build the runtime and the probe first (from the repository root):

```bash
RCCL_SRC=/path/to/rccl CODECS_DIR=/path/to/coccl-codecs make new
make probe
```

`make probe` builds `build/bin/coccl_probe`; the tuner invokes it automatically.

## Measured baselines (2n8r, DietGPU)

| Metric | Result |
|---|---|
| Cold start from empty DB | **50.7 s** |
| Warm cache hit | **3.7 ms** (0 mpirun) |
| Blind eval (136 candidate plans) | **Top-3 regret 0.05%** |
| Real gradient AG (2n8r) | **1.26×–1.29×**, bit-exact / zero error |
| RS / AR | **zero regression** (5% safety gate) |

## One-shot tune + TOML export

Call the engine directly (from the repository root):

```bash
source build/env.sh
export COCCL_TUNER_AUTO=1
python3 tools/tuner/incremental_engine.py \
  --tune \
  --export-toml "$PWD/configs/tuned_2n8r_dietgpu.toml" \
  --nodes 2 --local-ranks 4 \
  --hostfile /path/to/hostfile \
  --rsh /path/to/rsh.sh \
  --probe-bin "$PWD/build/bin/coccl_probe" \
  --probe-toml "$COCCL_CONFIG_FILE" \
  --compressor dietgpu \
  --grad-file none
```

`--grad-file none` uses the built-in calibrated synthetic distribution; pass a
gradient sample path to use real data instead.

Status-only (no probe, <5 ms): add `--status-only`.
With `COCCL_TUNER_AUTO=0`, a cache miss returns `fallback_native` with 0 mpirun
and prints the exact hint command to run later.

## Gradient sample priority (Tier 1 → 4)

1. `--grad-file <path>` (CLI; `none`/`synthetic` forces synthetic)
2. `COCCL_TUNER_SAMPLE_FILE=<path>`
3. `tools/tuner/data_sample/dp_grad_16mb.f32` (optional local sample)
4. Built-in calibrated synthetic distribution (`coccl-synthetic-calibrated-v1`)

The sample fingerprint (size + head/tail SHA-256) is part of `plugin_key`, so
switching samples correctly invalidates plugin basis while reusing hardware basis.

## Environment variables

| Var | Meaning |
|---|---|
| `COCCL_TUNER_AUTO=1\|0` | `1`: auto-run needed probe on miss; `0`: never probe (safe fallback) |
| `COCCL_ENABLE=1` | Master switch enabling the COCCL layer (0 = bit-identical bypass) |
| `COCCL_CONFIG_FILE=...` | COCCL TOML config (also `--probe-toml` default) |
| `COCCL_BUFFER_BACKEND=legacy` | Use legacy buffer backend (fingerprinted; default implicit legacy) |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | Fine-grain PCIe coherency for cross-node P2P (fingerprinted) |
| `COCCL_TUNER_DB_DIR=...` | Override local DB location (default `<repo>/.coccl_tuner_db`) |

## Local incremental DB (`.coccl_tuner_db/`)

```
.coccl_tuner_db/
  hardware_basis/<hw_key>.json                # hardware + transport basis
  plugin_basis/<hw_key>__<plugin_key>.json    # plugin codec/rho + sample basis
  plans/<hw_key>__<plugin_key>.json           # tuned plans (+ reserved fields)
  index.json                                  # cumulative lightweight index
  logs/probe_<ts>_<scope>.{jsonl,err.log}     # raw probe transcripts
```

Writes are atomic (temp + fsync + rename). Reserved extension slots in `plans/`:
`schedule_id` (FW-4 Gurobi/MSCCL custom schedules) and `env` (snapshotted
environment dictionary), both schema-versioned as `coccl.tuner.plans.v1`.

## Phase 4.1 boundary regression status

All four boundary classes were tested and passed with **`rc=0 / errs=0`**:

1. Tiny / empty messages (including 0-byte payloads)
2. Non-Sum reductions — `Max` / `Min`
3. Group mixed-batch calls (multiple collectives/groups interleaved)
4. Unsupported dtype — `int32` (falls back cleanly)

**Known limitation:** under HIP Graph Capture, compression must currently be
disabled; a `cudaStreamIsCapturing` guard is pending a follow-up C++ change
(no C++ changes in Phase 4.1).

## M5.2 orthogonal candidate decoupling & A/B validation

The candidate generator now enumerates **orthogonal 5-axis per-leg knobs**
(algorithm / chunking / pipelining / threshold / buffer-mode) independently per
collective leg, instead of coupled composite templates. The DAG simulator adds
**guarded tail extrapolation** over `[0, ∞)` (piecewise fit clamped to the
measured basis, never extrapolating a negative or below-observed latency), and
the TOML exporter automatically emits `native_algo=ring` when the search selects
an orthogonal override over the native default.

Validation — `Llama-1B seq512`, same-window 5-arm controlled A/B on 2n8r:

| Arm | Mean (ms) | Median (ms) | Min (ms) | Note |
|---|---|---|---|---|
| `base_20` (native) | 383.86 | 383.10 | 369.70 | baseline |
| `tuned_20` (new lib + auto tuned TOML) | **384.24** | **382.50** | **352.10** | min **−4.8%** vs native |
| `armA` (native_algo=ring disabled) | 416.97 | — | 325.20 | min **−12.0%** |
| `armB` (new lib + manual `v3-coccl` TOML) | 412.93 | — | — | auto tuner beats manual v3 by **−7.0%** |
| `armC` (old lib + old `v3` TOML, rerun) | 455.56 | — | — | external IB congestion jitter; new stack **−15.7%** |

Cold-start remains **< 60 s** (measured 50.7 s from an empty DB), with the
orthogonal candidate space fitting within the same probe budget.

## M5.4 envelope-guided multi-fidelity search

`incremental_engine.py` now exposes `--search-mode envelope|grid` (default
`envelope`). Envelope mode replaces the fixed grid sweep with an adaptive
multi-fidelity search: sentinel splitting locates the knee/boundary regions and
tail-ray intersection prunes the value range, so far fewer probe cases are
needed to reach the same (or better) plan.

```bash
# default: envelope mode (all extra arguments as in the one-shot example above)
python3 tools/tuner/incremental_engine.py --tune --search-mode envelope ...

# legacy fixed-grid search (reproducible comparison)
python3 tools/tuner/incremental_engine.py --tune --search-mode grid ...
```

Dual-node clean acceptance (2n8r, empty DB cold start, zero hand edits to TOML):

| Metric | Envelope (`M5.4`) | Grid (legacy) |
|---|---|---|
| Cold start (basis + search) | **51.37 s** (13.49 s + 37.87 s) | 67.14 s |
| Probe cases | **63** (RS: 10) | ~106 |

Offline synthetic hidden-double-knee test (`[16.0M, 63.0M]`): **100% PASS**.
End-to-end `Llama-1B seq512` 20-step training on 2 nodes:

| Metric | Native | Tuned (exported TOML) | Delta |
|---|---|---|---|
| Mean | 376.94 ms | **322.33 ms** | **−14.49% (1.169×)** |
| Median | 377.30 ms | **321.50 ms** | **−14.79% (1.174×)** |
| Quietest step | — | **317.4 ms** | — |
