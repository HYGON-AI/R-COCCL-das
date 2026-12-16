# Release preparation

## Source and attribution

- Use [BASE](../BASE), [NOTICE](../NOTICE), and the
  [third-party inventory](../THIRD_PARTY_NOTICES.md) to review provenance for
  the release commit. Resolve the pending full source pins, source access,
  licenses, and ownership classifications before making copyright changes
  or approving a release. Preserve the upstream copyright and license texts.
- Keep HCU-facing descriptions in HCU terminology. Review legitimate legacy
  names separately rather than changing interfaces to clear a text match:

  | Retained name and location | Why it is retained |
  | --- | --- |
  | `coccl-codecs-dcu` in the root `Makefile`, scripts, and docs | Companion repository name and existing sibling-directory discovery path. |
  | `--gres=dcu:4` in `examples/slurm-smoke.sbatch` | Cluster-defined Slurm resource name, not a platform label. |
  | `__HIP_PLATFORM_AMD__` in the runtime and integration patch | HIP compiler/platform macro used in build decisions. |
  | `sdp4bit_dcu`, `SDP4BIT_DCU_*`, and other legacy patch identifiers | Vendor source locations, build variables, or shared-library names. |
  | Historical platform wording in the integration patch and vendor files | Preserves upstream/base context and compatibility with re-running preparation on an already patched tree. Not a new HCU runtime message. |
  | Historical upstream source IDs and names in `BASE`, `CHANGELOG.md`, and the READMEs | Provenance, not a new platform name. |

## Project CI evidence

- A CPU job can validate shell syntax, parse the reference TOMLs and patch,
  and check that a synthetic package carries the notices. This is not a GPU
  build or an apply test against the pinned vendor base.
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
