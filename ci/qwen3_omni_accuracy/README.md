# Qwen3-Omni ASR CI

The GitHub Actions workflow for `dev/v0.33.0.rc1` installs the exact
`build-wheel` artifact in a separate HCU container and runs WenetSpeech
TEST_NET and TEST_MEETING. PR validation requires the `ready-hcu` approval
label and never publishes. Publication requires both splits to pass; see
[HCU CI](../README.hcu.md) for triggers, runners, and scheduling limitations.

Build, runtime preflight, and ASR jobs use `HCU_CI_IMAGE_V033`, falling back to
`${HARBOR_SITE}/hcu/base_env/vllm:0.33.0-latest`. Supply an approved DTK 26.10 /
Python 3.12 / vLLM 0.33 HCU image and record its resolved digest. The workflow
records the actual package versions rather than assuming a historical image.
Its existing HCU adapter and
vLLM plugin are retained. Dependency installation is constrained to the exact
torch/vLLM/HCU versions recorded by the build, and the test verifies those
versions again before inference. It imports Omni from the installed wheel and
checks accelerator availability before loading the model.
The evaluator calls the existing `load_omni_general_plugins()` hook before
constructing `Omni`, so HCU runtime activation precedes parallel-config health
checks in the frontend process.

The independent `hcu-runtime-check` job checks the untouched base image before
dependency installation: device nodes, driver library paths, PyTorch GPU
availability and allocations on two devices. The ASR job repeats the check in
its own container before importing Omni/FlashAttention. Runner/image library
paths take precedence over the bundled DTK fallback libraries. HCU device access
must be configured in the Docker executor on the runner, including `/dev/mkfd`
when required by the node driver; job YAML cannot add a Docker `--device` mount.

The runner needs the model at `QWEN3_MODEL` and WenetSpeech manifests and
segments at `WENET_MANIFEST_DIR` and `WENET_DATA_ROOT`. If prepared manifests
are unavailable, `QWEN3_ACCURACY_ROOT` must contain the raw WenetSpeech data.
`WENET_SAMPLE_SIZE=0` means both complete splits: 24,774 and 8,370 rows.
The checked-in deployment uses TP2 and `FLASH_ATTN`. `FLASH_ATTN_CLASSIC` from the previous CI is not a
valid backend name in this runtime. The pre-inference environment check asks
vLLM to validate the deployment's backend name before engine startup.
Reports are stored under
`report/qwen3_omni/$CI_JOB_ID` even when the test fails.

`QWEN3_INIT_TIMEOUT` and `QWEN3_STAGE_INIT_TIMEOUT` default to 7200 seconds.
The ASR step retains a 47-hour test deadline. Per-split `run.json` records both startup
timeouts alongside the dataset and quality-gate settings.

`WENET_NET_MAX_CER` and `WENET_MEETING_MAX_CER` currently retain the earlier
CI limits of 0.0672 (6.72%) and 0.0788 (7.88%). These are provisional regression
limits carried forward to 0.33, not a measured 0.33 baseline. Empty results,
missing/duplicate predictions, inference errors, invalid CER or exceeding a
threshold fail the job. Both splits are attempted even if the first fails.
