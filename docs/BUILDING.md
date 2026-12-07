# Building

## Requirements

- Hygon DTK 26.04 (`hipcc`, HIP runtime), gfx936 GPUs
- C++17 compiler, CMake 3.x, GNU make
- the regular RCCL build dependencies (see upstream RCCL 2.22.3)
- optional: MPI for the test programs in `tests/`

The base tree is Hygon `custom-rccl`, branch `r-coccl-2.22.3`, commit
`75036cd` (AMD RCCL 2.22.3 plus DTK patches). The exact values are recorded in
[`BASE`](../BASE).

## 1. Get the base tree

```bash
git clone http://developer.sourcefind.cn/codes/OpenDAS/custom-rccl.git \
    -b r-coccl-2.22.3 rccl
cd rccl && git checkout 75036cd
```

## 2. Apply the integration patch and install the runtime

```bash
./scripts/prepare.sh /path/to/rccl
```

The script:

1. verifies `makefiles/version.mk` says 2.22.3;
2. verifies the git HEAD is the recorded base (override with
   `COCCL_ALLOW_BASE_MISMATCH=1` for a clean upstream tree);
3. applies `patches/rccl-2.22.3-coccl-hooks.patch`;
4. replaces `<rccl>/src/coccl-extend` with this repository's runtime.

## 3. Build

```bash
./scripts/build.sh /path/to/rccl          # make -j$(nproc) new
```

Artifacts:

| Path | Contents |
|---|---|
| `build-extend/librccl.so.1.0` | RCCL with the COCCL hooks |
| `build-extend/coccl_plugins/libraw.so` | in-tree pass-through codec |
| `build-extend/coccl_plugins/libp2p.so` | in-tree framed pass-through codec |

The legacy Haiguang layer (`src/misc/coccl`, `make legacy`) is not part of this
line; use `make new` (default) or `make off`.

## 4. Install external codecs

`dietgpu` and `sdp4bit` are built from the companion `coccl-codecs-dcu`
repository. Copy the resulting `.so` files into
`build-extend/coccl_plugins/`, or into the `plugins/` directory of a packaged
bundle:

```bash
cp /path/to/libdietgpu.so /path/to/rccl/build-extend/coccl_plugins/
```

Only install libs you intend to list in `compressor_plugins.compressors`;
unlisted libraries are never loaded.

## 5. Validate

```bash
./scripts/check.sh /path/to/rccl          # ldd, exported symbol, dlopen
SMOKE_BIN=/path/to/allgather ./scripts/smoke.sh 1n4r 67108864 5
```

The smoke run needs a CC-Bench-compatible AllGather binary; see
[`scripts/smoke.sh`](../scripts/smoke.sh) for the flags and overrides.
The default 1n4r profile forces compression, so install `libdietgpu.so` first;
for a native-only smoke without codecs use
`SMOKE_CFG=configs/1n4r-native.toml`.

## 6. Package a bundle

```bash
./scripts/package.sh /path/to/rccl /opt/coccl /path/to/libdietgpu.so
/opt/coccl/check.sh
```

The bundle layout is `lib/`, `plugins/`, `cfg/`, `check.sh`, `env.sh`. The
reference configs use `library_path = "../plugins"`, which resolves relative to
the config file and therefore works unchanged in the bundle.

## Fresh-clone check

Before publishing or tagging, build from a fresh clone of the base tree:

```bash
git clone <base> /tmp/rccl-fresh && cd /tmp/rccl-fresh && git checkout 75036cd
/path/to/repo/scripts/prepare.sh /tmp/rccl-fresh
/path/to/repo/scripts/build.sh /tmp/rccl-fresh
```

## Troubleshooting

- `the integration patch does not apply`: wrong base commit, or the tree
  already contains part of the patch. Restore it from the recorded base.
- `no such file: src/coccl-extend`: `prepare.sh` was not run in that tree.
- plugins missing at runtime: `compressor_plugins.library_path` is resolved
  relative to the config file; verify the path and the `lib<name>.so` name.
