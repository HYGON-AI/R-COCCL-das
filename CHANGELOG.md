# Changelog

## 0.3.0 (2026-12-27)

- Synced `src/coccl-extend` to upstream commit `bc60861` (M1/M2 plan compiler,
  per-stage collective config, probe API, M5.4 envelope-guided tuner basis).
- Regenerated the L1 patch against the public `HYGON-AI/rccl-dtk` branch
  `dtk-26.04` (`5c890362fee6dedf3a8febc00cc15bbb3a18199e`); it keeps the
  `src/enqueue.cc` `UserAlgo` guards (11 files total) and restores the
  upstream `Makefile` copyright header (no upstream copyright/license notice
  is deleted).
- Added `tools/tuner/` (local incremental basis tuner, candidate/DAG search,
  TOML exporter, M5.4 envelope searcher) and `tools/probe/` (`coccl_probe`
  source); build the probe with `make probe` into `build/bin/coccl_probe`.
- The root Makefile defaults to the single GPU architecture `ARCH=gfx936`
  (override with e.g. `ARCH=gfx938`) and accepts `CODECS_TARGETS` (e.g. `dietgpu`) to skip the long
  `sdp4bit` codec build; `scripts/build.sh` isolates RCCL's own build
  directory from the outer Makefile's `BUILD_DIR`/`MAKEFLAGS`.
- Kept the open-source review changes (`LICENSE.txt`, `NOTICE`,
  `THIRD_PARTY_NOTICES.md`, `docs/RELEASING.md`, `tests/check-compliance.sh`,
  `scripts/hcu-build-log.sh`, HCU build-log filtering in `make rccl-build` and
  `make tests`, `make check-compliance`).
- Version bumped to 0.3.0.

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
