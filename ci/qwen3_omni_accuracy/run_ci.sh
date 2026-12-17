#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Run only against build-wheel artifacts; never import the checkout's package.
set -euo pipefail

: "${CI_PROJECT_DIR:?}"
: "${CI_JOB_ID:?}"
: "${QWEN3_MODEL:?Set the model directory inside the container}"
: "${WENET_MANIFEST_DIR:?Set the prepared manifest directory}"
: "${WENET_DATA_ROOT:?Set the segments directory}"
: "${WENET_NET_MAX_CER:?Set measured TEST_NET CER threshold}"
: "${WENET_MEETING_MAX_CER:?Set measured TEST_MEETING CER threshold}"

SCRIPTS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPORT="$CI_PROJECT_DIR/report/qwen3_omni/$CI_JOB_ID"
mkdir -p "$REPORT"
exec > >(tee "$REPORT/job.log") 2>&1
BUILD_ROOT="$CI_PROJECT_DIR/output"
cp "$BUILD_ROOT"/build-{commit.txt,environment.json,dtk.txt} "$REPORT/"

# All model/data paths must be container-visible absolute paths.
if [[ "$QWEN3_MODEL" != /* ]] || [ ! -d "$QWEN3_MODEL" ]; then
  echo "QWEN3_MODEL must name an existing absolute directory: $QWEN3_MODEL" >&2
  exit 1
fi

cd /tmp
unset PYTHONPATH
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}/opt/dtk/.hyhal/hsa/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib"
python -u "$SCRIPTS/check_hcu_runtime.py" 2>&1 | tee "$REPORT/gpu-preflight.log"
printf 'VLLM_ROCM_USE_AITER_MOE=%s\n' "${VLLM_ROCM_USE_AITER_MOE:-unset}"
if [ -r /opt/dtk/.info/rocm_version ]; then
  ACTUAL_DTK_VERSION="$(tr -cd '0-9' < /opt/dtk/.info/rocm_version)"
elif [ -n "${DTK_VERSION:-}" ]; then
  ACTUAL_DTK_VERSION="$(printf '%s' "$DTK_VERSION" | tr -cd '0-9')"
else
  echo 'Unable to determine DTK version in the test image' >&2
  exit 1
fi
test "$ACTUAL_DTK_VERSION" = "$(cat "$BUILD_ROOT/build-dtk.txt")"
cd "$CI_PROJECT_DIR"
sha256sum --check output/SHA256SUMS
cd /tmp
set -- "$BUILD_ROOT"/*.whl
test "$#" -eq 1 && test -f "$1"
# Keep the base image's HCU runtime, torch and vLLM while resolving Omni's deps.
python - "$BUILD_ROOT/build-environment.json" "$REPORT/base-constraints.txt" <<'PY'
import json
import sys
from pathlib import Path
environment = json.loads(Path(sys.argv[1]).read_text())
excluded = {"python", "image", "dtk"}
constraints = [f"{name}=={version}" for name, version in environment.items() if name not in excluded]
Path(sys.argv[2]).write_text("\n".join(constraints) + "\n")
PY
python -m pip install --no-deps --index-url https://pypi.org/simple \
  'cosmos-guardrail>=0.3.1' 'retinaface-py>=0.0.2'
python -m pip install --constraint "$REPORT/base-constraints.txt" \
  "$1" -r "$SCRIPTS/requirements-ci.txt"
python -m pip freeze > "$REPORT/environment.txt"
python -c 'import pathlib, vllm_omni; from vllm_omni import Omni; p = pathlib.Path(vllm_omni.__file__).resolve(); print(f"Testing installed wheel: {p}"); assert "site-packages" in p.parts or "dist-packages" in p.parts'
python "$SCRIPTS/check_environment.py" "$BUILD_ROOT/build-environment.json" \
  "$SCRIPTS/qwen3_omni_thinker_tp2_eval.yaml"
sha256sum "$1" > "$REPORT/wheel.sha256"

if [ ! -r "$WENET_MANIFEST_DIR/wenetspeech_test_net.jsonl" ] || \
   [ ! -r "$WENET_MANIFEST_DIR/wenetspeech_test_meeting.jsonl" ] || \
   [ ! -d "$WENET_DATA_ROOT" ]; then
  # Use the handoff's raw data, but never write into the shared dataset.
  RAW_ROOT="${QWEN3_ACCURACY_ROOT:?}/WenetSpeech/datasets/data_untar"
  if [ ! -r "$RAW_ROOT/WenetSpeech.json" ]; then
    echo "Neither prepared manifests nor $RAW_ROOT/WenetSpeech.json are visible. Check runner mounts." >&2
    exit 1
  fi
  WENET_MANIFEST_DIR="$CI_PROJECT_DIR/.qwen3-data/$CI_JOB_ID"
  WENET_DATA_ROOT="$WENET_MANIFEST_DIR/segments"
  echo "Preparing ${WENET_SAMPLE_SIZE:-0} samples per split from $RAW_ROOT"
  python -m pip install -r "$SCRIPTS/requirements-ci.txt"
  python "$SCRIPTS/prepare_wenetspeech.py" \
    --json "$RAW_ROOT/WenetSpeech.json" --data-root "$RAW_ROOT" \
    --output-dir "$WENET_MANIFEST_DIR" --segment-dir "$WENET_DATA_ROOT" \
    --sample-size "${WENET_SAMPLE_SIZE:-0}"
fi
for PATH_VAR in WENET_MANIFEST_DIR WENET_DATA_ROOT; do
  [[ "${!PATH_VAR}" == /* ]] && test -d "${!PATH_VAR}"
done
if [ "${WENET_SAMPLE_SIZE:-0}" = 0 ]; then
  for SPEC in 'net 24774' 'meeting 8370'; do
    read -r SPLIT EXPECTED <<< "$SPEC"
    MANIFEST="$WENET_MANIFEST_DIR/wenetspeech_test_${SPLIT}.jsonl"
    ACTUAL="$(wc -l < "$MANIFEST")"
    echo "TEST_${SPLIT}: ${ACTUAL}/${EXPECTED} manifest rows"
    if [ "$ACTUAL" -ne "$EXPECTED" ]; then
      echo "Full-dataset CI requires ${EXPECTED} TEST_${SPLIT} rows; check the prepared manifest" >&2
      exit 1
    fi
  done
fi

cleanup_vllm_workers() {
  local attempt pids
  for ((attempt=0; attempt<5; attempt++)); do
    mapfile -t pids < <(ps -eo pid=,comm= | awk -v self="$$" '$1 != 1 && $1 != self && $2 ~ /^python([0-9.]*)?$/ {print $1}')
    [ "${#pids[@]}" -eq 0 ] && return 0
    echo "Stopping residual vLLM Python processes after split: ${pids[*]}"
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 1
  done
  mapfile -t pids < <(ps -eo pid=,comm= | awk -v self="$$" '$1 != 1 && $1 != self && $2 ~ /^python([0-9.]*)?$/ {print $1}')
  if [ "${#pids[@]}" -gt 0 ]; then
    echo "Force stopping residual vLLM Python processes: ${pids[*]}"
    kill -KILL "${pids[@]}" 2>/dev/null || true
    sleep 1
  fi
}

# Run both splits even if the first fails, and fail the job if either fails.
STATUS=0
for SPLIT in net meeting; do
  if [ "$SPLIT" = net ]; then
    MAX_CER="$WENET_NET_MAX_CER"
  else
    MAX_CER="$WENET_MEETING_MAX_CER"
  fi
  if python "$SCRIPTS/run_ci_asr.py" \
    --manifest "$WENET_MANIFEST_DIR/wenetspeech_test_${SPLIT}.jsonl" \
    --data-root "$WENET_DATA_ROOT" \
    --model "$QWEN3_MODEL" \
    --deploy-config "$SCRIPTS/qwen3_omni_thinker_tp2_eval.yaml" \
    --init-timeout "${QWEN3_INIT_TIMEOUT:-7200}" \
    --stage-init-timeout "${QWEN3_STAGE_INIT_TIMEOUT:-7200}" \
    --sample-size "${WENET_SAMPLE_SIZE:-0}" \
    --max-cer "$MAX_CER" \
    --output-dir "$REPORT/$SPLIT" 2>&1 | tee "$REPORT/$SPLIT.log"; then
    echo "$SPLIT: PASS"
  else
    echo "$SPLIT: FAIL"
    STATUS=1
  fi
  cleanup_vllm_workers
done
exit "$STATUS"
