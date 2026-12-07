# Compressor plugin ABI (v9)

A compressor plugin is a C++17 shared library implementing the public SDK in
`src/coccl-extend/include/compressor_plugin/`. Plugins include only public
headers, their own sources, and (optionally) a codec. They must not include
`core/` headers.

## Loading

The runtime loads `<compressor_plugins.library_path>/lib<name>.so` only for
names listed in `compressor_plugins.compressors`. The library must export:

```c
extern "C" const cocclCompressorPlugin* cocclGetCompressorPlugin();
```

A missing library, a missing symbol, or an ABI other than 9 fails communicator
initialisation with a diagnostic naming the plugin.

Plugins are loaded once per process. Codec state that must outlive one
collective goes in `Context::persistent()` or `Context::instance()`; device
workspace for the duration of a call goes in `Context::scratch()`.

## Layout contract

| Contract | How |
|---|---|
| Fixed layout | every logical chunk has a predictable encoded size; call `Output::commitBytes()` |
| Framed layout | per-chunk payload sizes vary; set `kFramed = true`, write one metadata entry per chunk, call `Output::commitFrames()` |

Framed layout is for genuinely variable-length codecs. COCCL exchanges frame
sizes and sends only the actual payload of each frame.

If an encoding is not smaller than the input, call
`output.passthrough(input, context.stream())`. In framed mode, mark every frame
`Encoded` or `Raw` and set its actual `payloadBytes`.

Implement `encodedSizeBound()` when shape and config give a safe upper bound;
otherwise the planner uses the raw size.

A byte-oriented lossless codec may declare:

```cpp
static constexpr bool kBytewiseLossless = true;
```

This routes Int8, Int32 and Int64 data through it. Do not declare it for lossy
or datatype-specific formats.

## Callbacks

| Callback | Purpose |
|---|---|
| `configure(ConfigReader&, Config&, const ConfigContext&)` | parse `[scope.config]`, reject unknown keys |
| `encodedSizeBound(shape, &bytes, context)` | optional host-only upper bound |
| `compress(input, output, context)` | encode |
| `decompress(input, output, context)` | decode |
| `decompressReduce(...)` | optional fused decode + reduce |
| `decompressReduceCompress(...)` | optional fused decode + reduce + re-encode |

Rules inside a callback:

- launch all work on `Context::stream()`;
- do not allocate device memory, register NCCL memory, communicate, or
  synchronize the host;
- return `ncclSuccess` only after committing the actual output size.

## Registration

```cpp
COCCL_REGISTER_COMPRESSOR("mycodec", MyCompressor)
```

The name must match the `lib<name>.so` file name and the TOML entry.

## Examples

- `src/coccl-extend/extensions/compressor_plugin/raw/raw.cc` — fixed
  pass-through reference.
- `src/coccl-extend/extensions/compressor_plugin/p2p/p2p.cc` — framed
  pass-through used by the AllReduce profile.
- the companion `coccl-codecs-dcu` repository — `dietgpu` (framed, bytewise
  lossless) and `sdp4bit` (lossy, fused reductions).

## Testing checklist

For every supported datatype and representative chunk/partial-group shape:

1. `nm -D lib<name>.so | grep cocclGetCompressorPlugin`;
2. encode/decode round trip, bit comparison;
3. raw passthrough path;
4. output guard bytes (no writes past `capacityBytes()`);
5. forced-compression runs with `threshold_bytes = 0` under `mpirun`.
