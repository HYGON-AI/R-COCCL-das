# Correctness and losslessness

The shipped lossless path is `dietgpu` for data movement and reductions, and
`p2p` (framed pass-through, no compression) for AllReduce.

## What "lossless" means here

- The codec is **bytewise lossless**: decompression reconstructs the exact
  input bits. This was verified on full 32-bit adversarial patterns, including
  NaNs, denormals, infinities, and every exponent.
- Transport and framing introduce no bit changes.
- **Float reductions** still differ from native, but only because floating-point
  addition is not associative. The codec does not alter any value.

Measured results on gfx936 / DTK 26.04:

| Operation | Result |
|---|---|
| AllGather (float and int) | byte-identical to native |
| AllToAll (float and int) | byte-identical to native |
| ReduceScatter, integer | bit-identical to native, including the 8-rank framed path |
| AllReduce, integer | bit-identical to native |
| ReduceScatter / AllReduce, float | differs by summation order only |
| bf16 AllGather / ReduceScatter / AllReduce | bit-identical when the codec is built with bf16 support |

For float reductions the measured difference was `4.8e-7` absolute on results
of magnitude ~3 (about 2 ulp). The compressed path matched a fixed sequential
fp32 sum in rank order 0→1→2→3; native matched the reverse order 3→2→1→0.

State this precisely: **the codec and transport are lossless; float reduction
is an ordinary fp addition with a different association order.** Native RCCL
itself changes float bits when its own algorithm changes (ring vs tree).

## Verification configurations

- `configs/1n4r-smoke.toml` — one node, forced compression on every call.
- `configs/2n8r-lossless-forced.toml` — two nodes, forced compression, same
  algorithms as the deployment profile.

Use `0` thresholds only for verification. Deployment profiles use the measured
thresholds (see [CONFIGURATION.md](CONFIGURATION.md#thresholds)).

## Test programs

`tests/` contains two MPI programs:

### `agbit` — AllGather bit-pattern test

Fills each rank's send buffer with xorshift32 words, so NaNs, denormals,
infinities and every exponent appear. After AllGather each rank compares its
input against the expected block, bit for bit.

```bash
make -C tests
mpirun -np 4 ./tests/agbit 16777216        # 64 MiB of 32-bit words per rank
```

Run it twice: once with `COCCL_ENABLE=0` (native reference) and once with the
forced config. Both runs must report zero mismatches.

### `rsdump` — per-rank ReduceScatter dump

Writes each rank's ReduceScatter receive buffer to its own file, avoiding
multi-writer races in generic benchmark dumpers.

```bash
mpirun -np 4 ./tests/rsdump int   33554432 /tmp/rsdump native
mpirun -np 4 ./tests/rsdump int   33554432 /tmp/rsdump compressed
cmp /tmp/rsdump/native.r0 /tmp/rsdump/compressed.r0    # integers must match
```

For `float`, compare with `relative_err` instead of `cmp`: the values differ
only by summation order (see above).

## Reporting a discrepancy

Include the configuration file, rank count, collective, datatype, element
count, and the first differing offset. For reductions, dump with `rsdump`
rather than a generic benchmark so each rank has its own file.

## Known limitation

`sdp4bit` is a **lossy** codec (4/8-bit quantization). It is not part of the
lossless path and is not recommended for training. An intermittent NaN in
training runs with `sdp4bit` is a known open issue in the codec repository.
