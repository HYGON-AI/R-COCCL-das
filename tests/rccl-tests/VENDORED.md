# Vendored RCCL Tests subset

Public comparison reference: [ROCm/rccl-tests][upstream], `therock-7.11`,
commit `5272cd16efeeb5012f17e5541a39af9de6aa9eae`.

Of the 24 vendored files, 21 are byte-identical to the corresponding files at
that commit, including `LICENSE.txt` and `NOTICES.txt`. Three files differ:

- `src/all_gather.cu`: one blank line removed.
- `src/common.cu`: local changes to multi-device grouping, pre-timing
  synchronization, timing diagnostics, and bias-buffer accounting/allocation.
- `src/sendrecv.cu`: local rank-zero fan-out instead of the upstream peer pair.

The comparison pin is not proof of the original import revision or authorship
of the inherited differences. Keep the upstream notices intact. The local
build integration is outside this directory in `tests/Makefile`.

[upstream]: https://github.com/ROCm/rccl-tests/tree/5272cd16efeeb5012f17e5541a39af9de6aa9eae
