# Third-party notices

The repository's [LICENSE](LICENSE) does not replace any third-party license.
The paths below refer to the source tree unless marked as bundle paths.

## Vendored source

| Component and upstream | Fixed revision | License and local path | Modifications |
| --- | --- | --- | --- |
| [toml++][toml] | `v3.4.0`, `30172438cee64926dc41fdd9c11fb3ba5b2ba9de` | MIT; `src/coccl-extend/core/config/third_party/tomlplusplus/` ([license](src/coccl-extend/core/config/third_party/tomlplusplus/LICENSE)). Runtime bundles copy the license to `licenses/tomlplusplus.txt`. | `toml.hpp` and `LICENSE` are byte-identical to upstream. |
| [ROCm RCCL Tests][rccl-tests] | `therock-7.11`, `5272cd16efeeb5012f17e5541a39af9de6aa9eae` (comparison reference; import revision not confirmed) | BSD-3-Clause; `tests/rccl-tests/`. Preserve both the [license](tests/rccl-tests/LICENSE.txt) and [notices](tests/rccl-tests/NOTICES.txt), including the additional upstream notices for `nccl-tests`. Source tests are not included in the runtime bundle. | 21 identical files, three files with inherited changes. See [the file-level record](tests/rccl-tests/VENDORED.md). |

## Patch and runtime provenance

- **RCCL integration** (`patches/rccl-2.22.3-coccl-hooks.patch`): a patch for
  the public Hygon `rccl-dtk` repository
  (`https://github.com/HYGON-AI/rccl-dtk`, branch `dtk-26.04`, commit
  `5c890362fee6dedf3a8febc00cc15bbb3a18199e`), based on RCCL 2.22.3
  (BSD-3-Clause attribution in [NOTICE](NOTICE)). [BASE](BASE) records the
  same repository, branch, and full commit SHA; `scripts/prepare.sh` checks
  it before applying the patch. Do not substitute AMD RCCL's version tag for
  this pin.
- **COCCL runtime** (`src/coccl-extend/`): [NOTICE](NOTICE) preserves the
  historical NVIDIA COCCL attribution and records the reviewed Hygon
  contribution. The audit comparison is `https://github.com/hpdps-group/coccl.git`,
  branch `coccl_dcu`, commit `03ba23d499f2da29382823b2678091751b9c1437`.
  Its original BSD-3-Clause text is preserved as [LICENSE.txt](LICENSE.txt)
  and is included in runtime bundles. [BASE](BASE) records the runtime
  snapshot `COCCL_SOURCE_COMMIT=bc60861999eef4d07eee9cc22748f256dd17a6c0`
  (v0.3.0). Confirm the full import revision, applicable licenses, and
  remaining file-level ownership before approving redistribution.

Hygon DTK and the optional `coccl-codecs-dcu` source are not vendored here.
`make package` can include already-staged or separately supplied plugin
binaries. Before distributing those binaries, identify each build's exact
source and include its license, attribution, and any required accompanying
materials; this repository's license files do not cover external plugins.

[toml]: https://github.com/marzer/tomlplusplus/tree/30172438cee64926dc41fdd9c11fb3ba5b2ba9de
[rccl-tests]: https://github.com/ROCm/rccl-tests/tree/5272cd16efeeb5012f17e5541a39af9de6aa9eae
