# Qwen3-Omni ASR CI

The `dev_base_v0.33.0rc1` pipeline installs the exact `build-wheel` artifact in
a separate HCU test container and runs WenetSpeech TEST_NET and TEST_MEETING.
Both splits must finish successfully before nightly publication. MR pipelines
never publish; target-branch pushes and schedules publish after testing.

Both build and test use
`10.16.1.152:5000/hcu/base_env/vllm:0.33.0-ubuntu22.04-dtk2610-py3.12-20261130-2219`.
The image contains DTK 26.10, Python 3.12.12, torch
`2.13.0+dtk2610.2611271203.ga917fe` and vLLM
`0.33.0+dtk2610.torch2130.2611101131.g7364da`. Its existing HCU adapter and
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
The deployment uses TP2 and `TRITON_ATTN`, matching the vLLM 0.33 HCU adapter's
ordinary-attention default. `FLASH_ATTN_CLASSIC` from the previous CI is not a
valid backend name in this runtime. The pre-inference environment check asks
vLLM to validate the deployment's backend name before engine startup.
Reports are stored under
`report/qwen3_omni/$CI_JOB_ID` even when the test fails.

`QWEN3_INIT_TIMEOUT` and `QWEN3_STAGE_INIT_TIMEOUT` default to 7200 seconds.
The first run recorded 1891 seconds for weight loading alone, exceeding the
previous 1800-second startup deadline before warmup could finish. The overall
47-hour test deadline remains in place. Per-split `run.json` records both startup
timeouts alongside the dataset and quality-gate settings.

`WENET_NET_MAX_CER` and `WENET_MEETING_MAX_CER` currently retain the earlier
CI limits of 0.0672 (6.72%) and 0.0788 (7.88%). These are provisional regression
limits carried forward to 0.33, not a measured 0.33 baseline. Empty results,
missing/duplicate predictions, inference errors, invalid CER or exceeding a
threshold fail the job. Both splits are attempted even if the first fails.
