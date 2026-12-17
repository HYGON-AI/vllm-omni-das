# HCU wheel CI for Omni 0.33

GitHub Actions builds the current checkout with DTK 26.10 and vLLM 0.33,
checks the wheel metadata and runtime package data, repairs the wheel, and
records the build environment and checksums. A separate HCU job installs that
exact artifact and runs WenetSpeech TEST_NET (24,774 samples) and TEST_MEETING
(8,370 samples) on Qwen3-Omni with two HCU devices. Both splits must complete
within the configured CER thresholds before publication can run.

## Workflows and runners

- PRs targeting `dev/v0.33.0.rc1` use `.github/workflows/ci.yml`. A maintainer
  applies `ready-hcu` to approve the current PR revision. The workflow merges
  that revision into its base before building; PR validation does not publish.
- `.github/workflows/_build-test-wheel.yml` is the shared build and test workflow.
  Build jobs use `hygon-build`; runtime and ASR jobs use `hygon-bw1100-2card`.
- `.github/workflows/publish.yml` handles target-branch pushes, manual dispatch,
  and the scheduled event. GitHub runs scheduled workflows from the default
  branch; publication is additionally restricted to `dev/v0.33.0.rc1`. A cron
  entry alone does not establish a working nightly schedule for this branch.
- `.github/workflows/quality-gate.yml` runs the separate PR quality checks.

Configure `HCU_CI_IMAGE_V033` with the approved image reference. The current
fallback is `${HARBOR_SITE}/hcu/base_env/vllm:0.33.0-latest`; retain the resolved
image digest with delivery evidence rather than treating this mutable tag as
an immutable build input. The build records Python, torch, vLLM, HCU packages,
DTK, and the source revision. The test preserves the recorded package versions.

Build and test need the repository/organization variables `HARBOR_SITE`,
`PYPI_URL`, and `AICC_INSTALLER_URL` (or `RESOURCE_SERVER_URL` for its fallback).
Publication additionally needs the `PYPI_PASSWORD` secret. Do not put credentials
in source files. Dataset/model mounts and HCU device access must be configured
on the runners. See [ASR CI](qwen3_omni_accuracy/README.md) for runtime inputs.

Legacy GitLab branch names and variables are not the GitHub Actions contract.
Any remaining GitLab pipeline must be explicitly retired or separately
maintained by CI operations; this documentation does not disable external jobs.

## Manual build

In an existing compatible Python, DTK, torch, vLLM, and aicc environment:

```bash
VLLM_OMNI_VERSION_OVERRIDE=0.33.0rc1 bash build_hcu_wheel.sh
```

The helper installs packaging tools only. It does not install Omni's runtime
dependencies or replace the base image's torch, vLLM, or HCU plugin. The HCU
requirements select `onnxruntime==1.22.2`, allowing DTK local-version suffixes
without pinning one build suffix; upstream ROCm requirements remain unchanged.
The version requirement alone does not verify the runtime provider or backend.
Record the actual wheel origin, version, checksum, and backend validation for
the delivered environment. Build scripts and CI configuration are not evidence
that a full model evaluation or an external release has already passed.
