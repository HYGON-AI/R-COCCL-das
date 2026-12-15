# Vendored rccl-tests subset

These files are taken unmodified from AMD RCCL Tests (rccl-tests):

- `src/`: the 12 standard collective tests and their shared runtime
  (`common.*`, `timer.*`, `rccl_compat.h`, `nccl1_compat.h`, `rccl_float8.h`,
  `git_version.h`)
- `verifiable/verifiable.{cu,h}`: deterministic data/verification helper used
  by `common.cu`
- `LICENSE.txt`, `NOTICES.txt`

Only the build integration (`tests/Makefile` in this repository) is new.
The legacy `coccl*` benchmark sources from the development tree are not
included: they exercise the old Haiguang/DCU API and are not part of this
release line.
