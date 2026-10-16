#!/usr/bin/env bash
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
cp "$SCRIPTS"/build-{commit.txt,environment.json,dtk.txt} "$REPORT/"

# All model/data paths must be container-visible absolute paths.
for PATH_VAR in QWEN3_MODEL; do
  if [[ "${!PATH_VAR}" != /* ]] || [ ! -d "${!PATH_VAR}" ]; then
    echo "$PATH_VAR must name an existing absolute directory: ${!PATH_VAR}" >&2
    exit 1
  fi
done

cd /tmp
unset PYTHONPATH
export VLLM_WORKER_MULTIPROC_METHOD=spawn
printf 'VLLM_ROCM_USE_AITER_MOE=%s\n' "${VLLM_ROCM_USE_AITER_MOE:-unset}"
if [ -r /opt/dtk/.info/rocm_version ]; then
  ACTUAL_DTK_VERSION="$(tr -cd '0-9' < /opt/dtk/.info/rocm_version)"
elif [ -n "${DTK_VERSION:-}" ]; then
  ACTUAL_DTK_VERSION="$(printf '%s' "$DTK_VERSION" | tr -cd '0-9')"
else
  echo 'Unable to determine DTK version in the test image' >&2
  exit 1
fi
test "$ACTUAL_DTK_VERSION" = "$(cat "$SCRIPTS/build-dtk.txt")"
set -- "$CI_PROJECT_DIR"/output/*.whl
test "$#" -eq 1 && test -f "$1"
# Install dependencies copied from the same source revision as the wheel.
python -m pip install -r "$SCRIPTS/rocm.txt"
EXPECTED_TRANSFORMERS="$(python - "$SCRIPTS/build-environment.json" <<'PY'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())["transformers"])
PY
)"
python -m pip install --no-deps "transformers==${EXPECTED_TRANSFORMERS}"
python -m pip install 'librosa>=0.10,<0.12'
python -m pip install --upgrade --force-reinstall --no-deps "$1"
python -c 'import pathlib, vllm_omni; from vllm_omni import Omni; p = pathlib.Path(vllm_omni.__file__).resolve(); print(f"Testing installed wheel: {p}"); assert "site-packages" in p.parts or "dist-packages" in p.parts'
python "$SCRIPTS/check_environment.py" "$SCRIPTS/build-environment.json"
python -m pip freeze > "$REPORT/environment.txt"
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
  for attempt in 1 2 3 4 5; do
    pids="$(ps -eo pid=,comm= | awk -v self="$$" '$1 != 1 && $1 != self && $2 ~ /^python([0-9.]*)?$/ {print $1}')"
    [ -z "$pids" ] && return 0
    echo "Stopping residual vLLM Python processes after split: $pids"
    kill -TERM $pids 2>/dev/null || true
    sleep 1
  done
  pids="$(ps -eo pid=,comm= | awk -v self="$$" '$1 != 1 && $1 != self && $2 ~ /^python([0-9.]*)?$/ {print $1}')"
  if [ -n "$pids" ]; then
    echo "Force stopping residual vLLM Python processes: $pids"
    kill -KILL $pids 2>/dev/null || true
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
  GATE_ARGS=(--max-cer "$MAX_CER")
  TEST_TIMEOUT=()
  if [ "${QWEN3_DIAGNOSTIC_MODE:-0}" = 1 ]; then
    echo "Diagnostic mode: one-split inference must complete; CER threshold is not applied."
    GATE_ARGS=(--calibrate)
    TEST_TIMEOUT=(timeout -k 30s 40m)
  fi
  if "${TEST_TIMEOUT[@]}" python "$SCRIPTS/run_ci_asr.py" \
    --manifest "$WENET_MANIFEST_DIR/wenetspeech_test_${SPLIT}.jsonl" \
    --data-root "$WENET_DATA_ROOT" \
    --model "$QWEN3_MODEL" \
    --deploy-config "$SCRIPTS/qwen3_omni_thinker_tp2_eval.yaml" \
    --sample-size "${WENET_SAMPLE_SIZE:-0}" \
    "${GATE_ARGS[@]}" \
    --output-dir "$REPORT/$SPLIT" 2>&1 | tee "$REPORT/$SPLIT.log"; then
    echo "$SPLIT: PASS"
  else
    echo "$SPLIT: FAIL"
    STATUS=1
  fi
  cleanup_vllm_workers
done
exit "$STATUS"
