# Qwen3-Omni ASR CI

The `dev_base_v0.29.0rc1` pipeline builds an Omni wheel on merge requests and
pushes to the target branch. Merge requests then install that exact wheel in a
separate test job and run WenetSpeech TEST_NET and TEST_MEETING ASR evaluation.
Only a push to `dev_base_v0.29.0rc1` publishes the newly built wheel.

Both build and test use
`42.228.13.241:5000/jenkins/model_test_env/vllm:0.28.1rc1-latest` with
DTK 26.10. The test job additionally installs `vllm-plugin-das` ref
`v0.28.1-dev`. Before evaluating audio, it checks the actual DTK version,
Python/Torch/vLLM/Transformers versions, and imports `Omni` from the installed
wheel. This catches an upstream interface mismatch before model startup.

The runner needs the model at `QWEN3_MODEL` and WenetSpeech manifests and
segments at `WENET_MANIFEST_DIR` and `WENET_DATA_ROOT`. If prepared manifests
are unavailable, `QWEN3_ACCURACY_ROOT` must contain the raw WenetSpeech data.
`WENET_SAMPLE_SIZE=0` means both complete splits. Reports are stored under
`report/qwen3_omni/$CI_JOB_ID` even when the test fails.

`WENET_NET_MAX_CER` and `WENET_MEETING_MAX_CER` currently retain the earlier
0.25 baseline values. Recalibrate them from a successful 0.29.0rc1 run before
using them as final regression thresholds. The image tag and plugin branch can
move independently; pin their digests/commits once the combination is verified.
