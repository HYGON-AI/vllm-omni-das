# HCU wheel CI for Omni 0.33

The GitLab pipeline builds the current checkout on a DTK 26.10 / vLLM 0.33
base image. It checks the wheel version, metadata, archive integrity and runtime
package data, then saves the repaired wheel and build environment as artifacts.
A separate test job installs that wheel and runs the complete WenetSpeech
TEST_NET (24,774 samples) and TEST_MEETING (8,370 samples) ASR benchmarks on
Qwen3-Omni with two HCU devices. Both splits must be complete and within the
configured CER thresholds before the publish job can run.

- Merge requests targeting `dev_base_v0.33.0rc1`: build and run ASR tests.
- Pushes to `dev_base_v0.33.0rc1`: build, test and publish a nightly wheel.
- Scheduled pipelines targeting that branch: the same build and publish flow.
  Configure the schedule in GitLab; YAML alone does not create a schedule.
- Run pipeline in the GitLab UI on the target branch or `gcy/ci-omni-033`:
  build and run ASR tests. On the target branch, publishing is a separate
  manual job. Merge-request pipelines never publish.

CIUpload is upgraded from the internal index on every job. Publishing uses the
project's masked `devpi_nightly_password` variable and `DEVPI_URL` at
`http://12.12.12.201:9929/`. The DTK package basename selects the DTK 2610 index.
The runner must have the `nmz` tag and be able to pull `HCU_BUILD_IMAGE`.

For a manual wheel build in the same Python + DTK + torch + aicc environment:

```bash
VLLM_OMNI_VERSION_OVERRIDE=0.33.0rc1 bash build_hcu_wheel.sh
```

The build helper installs packaging tools only. It does not install Omni's
runtime dependencies or replace the base image's torch, vLLM or HCU plugin.
The wheel is built with `VLLM_OMNI_TARGET_DEVICE=hcu`, which selects the DTK
ONNX Runtime in `requirements/hcu.txt`; upstream ROCm requirements are unchanged.
The test job constrains torch, vLLM and HCU packages to their base-image versions.
See [ASR CI](qwen3_omni_accuracy/README.md) for datasets and quality gates.
