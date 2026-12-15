# Changelog

## 0.2.0 (2026-12-15)

- Synced `src/coccl-extend` to `coccl_dcu@127181b` and regenerated the L1
  patch against RCCL `75036cd`. Includes the P10 fix (network-receive
  temporary buffers isolated past the ping-pong bank), which resolves the
  intermittent NaN reported with `sdp4bit` on the training path.
- Added a repository-root `Makefile` as the single entry point:
  `make new` (prepare + build RCCL + stage + codecs), `make tests`,
  `make check`, `make smoke`, `make package`, `make calibrate`,
  `make calibrate-run`, `make clean`.
- `make new` stages a self-contained `build/{lib,include,plugins,cfg}` plus
  `build/env.sh`; `CODECS_DIR` is auto-detected when the codecs repository is
  cloned next to this one.
- Tests: `make tests` builds `agbit`, `rsdump` and the 12 standard rccl-tests
  binaries from a vendored, unmodified subset (`tests/rccl-tests/`, BSD-3).
  The old 47-target suite's legacy `coccl*` tests are not part of this
  release; this runtime hooks only the standard `nccl*` API.
- Added `scripts/stage.sh`, `scripts/build-codecs.sh`, `scripts/calibrate.sh`
  and the `tools/calibrate` per-machine calibration tool.
- Docs: rewrote README (English and Chinese) as a concise task-oriented guide;
  merged `docs/BUILDING.md` and `docs/CORRECTNESS.md` into the README and
  `docs/CONFIGURATION.md`; updated calibration and cluster-host placeholders.
- Version bumped to 0.2.0.

## 0.1.0 (2026-12-07)

- Initial public snapshot of the COCCL runtime (`coccl_dcu@b56e174`),
  L1 patch, reference configs, smoke/check/package scripts and docs.
