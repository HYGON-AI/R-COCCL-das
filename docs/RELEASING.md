# Release preparation

## Source and attribution

- Use [BASE](../BASE), [NOTICE](../NOTICE), and the
  [third-party inventory](../THIRD_PARTY_NOTICES.md) to review provenance for
  the release commit. Resolve the pending full source pins, source access,
  licenses, and ownership classifications before making copyright changes
  or approving a release. Preserve the upstream copyright and license texts.
- Review the root `Makefile` provenance before adding the upstream header:
  it first appears in this repository in `314edab`, and its recipes differ
  from the same-named file at the COCCL comparison pin. Confirm its origin
  rather than treating a matching filename as evidence of removed attribution.
- Reconcile the release application with the candidate `VERSION` before
  submitting for formal review.
- Keep HCU-facing descriptions in HCU terminology. Review legitimate legacy
  names separately rather than changing interfaces to clear a text match:

  | Retained name and location | Why it is retained |
  | --- | --- |
  | `coccl-codecs-dcu` in the root `Makefile`, scripts, and docs | Companion repository name and existing sibling-directory discovery path. |
  | `--gres=dcu:4` in `examples/slurm-smoke.sbatch` | Cluster-defined Slurm resource name, not a platform label. |
  | `__HIP_PLATFORM_AMD__` in the runtime and integration patch | HIP compiler/platform macro used in build decisions. |
  | `sdp4bit_dcu`, `SDP4BIT_DCU_*`, and other legacy patch identifiers | Vendor source locations, build variables, or shared-library names. |
  | Historical wording in upstream patch context and vendor files, and the legacy comment in `scripts/prepare.sh` | Existing upstream content or an exact match needed to detect and upgrade previously prepared vendor trees. Not a new HCU runtime message. |
  | Compiler macros, link names, and DTK paths in build rules, the log filter, and its test fixture | Real toolchain and dependency identifiers are not renamed; only their display is changed on HCU build entry points. |
  | Historical upstream source IDs and names in `BASE`, `CHANGELOG.md`, and the READMEs | Provenance, not a new platform name. |

## Project CI evidence

- Run `make check-compliance` (or `bash tests/check-compliance.sh`) locally.
  It checks the pinned upstream license text and tests HCU build output on
  synthetic success and failure commands, including the original exit status.
  It is not a replacement for the centralized repository and field scans.
- `make rccl-build` / `make new` and the root `make tests` use HCU build
  display filtering. It combines command stdout and stderr, shows progress
  for the performance test compile/link steps, and keeps the real arguments.
  Direct builds in the RCCL and tests subtrees keep normal command output.
- A CPU job can also validate shell syntax, parse the reference TOMLs and
  patch, and check that a synthetic package carries the notices. This is not
  a GPU build or an apply test against the full pinned vendor checkout.
- A project runner needs Linux with DTK, HIP, MPI, the pinned RCCL checkout,
  and four idle gfx936 devices for the single-node job. Run `make new`,
  `make check`, and `make tests`; run native AllGather and forced `dietgpu`
  AllGather on the same build. The forced job needs the external plugin.
  Capture the build/check logs, smoke result, and zero bit mismatches from
  `agbit` on every rank. Add an eight-device, two-node job only if that
  topology is covered by the release acceptance plan.
- The organization-managed Quality Gate, full-repository scans, required
  checks, and branch protection are separate from project CI. Record the
  formal review of the fixed release commit and the CI run in the release
  approval system; a local check does not replace either.
