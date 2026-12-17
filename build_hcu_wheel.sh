#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Build the vLLM-Omni HCU wheel in an existing DTK/PyTorch environment.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-dist}"
cd "$REPO_DIR"

command -v python >/dev/null || { echo 'python is required' >&2; exit 1; }
python -c 'import sys; assert (3, 10) <= sys.version_info[:2] < (3, 14)'
DTK_ROOT="${DTK_ROOT:-${ROCM_PATH:-/opt/dtk}}"
test -d "$DTK_ROOT" || { echo "DTK not found: $DTK_ROOT" >&2; exit 1; }
test -r "$DTK_ROOT/.info/rocm_version" || { echo "DTK version not found under $DTK_ROOT" >&2; exit 1; }
python -c 'import torch; print("torch:", torch.__version__)'
if ! command -v aicc >/dev/null 2>&1; then
  test -x "$DTK_ROOT/bin/aicc" || { echo "aicc not found in PATH or $DTK_ROOT/bin" >&2; exit 1; }
  export PATH="$DTK_ROOT/bin:$PATH"
fi
echo "DTK: $(cat "$DTK_ROOT/.info/rocm_version")"
echo "aicc: $(command -v aicc)"

python -m pip install 'build==1.6.0'
VLLM_OMNI_TARGET_DEVICE=rocm python -m pip install --editable .
VLLM_OMNI_TARGET_DEVICE=rocm python -m build --wheel --outdir "$OUTPUT_DIR"
shopt -s nullglob
wheels=("$OUTPUT_DIR"/vllm_omni-*.whl)
test "${#wheels[@]}" -eq 1 || { echo "Expected one wheel in $OUTPUT_DIR" >&2; exit 1; }
echo "Built: ${wheels[0]}"
