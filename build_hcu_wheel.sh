#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

# Package the current checkout; runtime/model dependencies are not build inputs.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-dist}"
cd "$REPO_DIR"

command -v python >/dev/null || { echo 'python is required' >&2; exit 1; }
python -c 'import sys; assert (3, 11) <= sys.version_info[:2] < (3, 14), sys.version'
DTK_ROOT="${DTK_ROOT:-${ROCM_PATH:-/opt/dtk}}"
test -r "$DTK_ROOT/.info/rocm_version" || { echo "DTK not found: $DTK_ROOT" >&2; exit 1; }
python -c 'import torch; print("torch:", torch.__version__)'
if ! command -v aicc >/dev/null 2>&1; then
    test -x "$DTK_ROOT/bin/aicc" || { echo "aicc not found in PATH or $DTK_ROOT/bin" >&2; exit 1; }
    export PATH="$DTK_ROOT/bin:$PATH"
fi
echo "DTK: $(cat "$DTK_ROOT/.info/rocm_version")"
echo "aicc: $(command -v aicc)"

# Reject stale output rather than repairing or uploading an earlier build.
shopt -s nullglob
wheels=("$OUTPUT_DIR"/*.whl)
test "${#wheels[@]}" -eq 0 || { echo "Output already contains wheels: $OUTPUT_DIR" >&2; exit 1; }

python -m pip install --no-cache-dir 'build>=1.2,<2'
VLLM_OMNI_TARGET_DEVICE="${VLLM_OMNI_TARGET_DEVICE:-hcu}" python -m build --wheel --outdir "$OUTPUT_DIR"
wheels=("$OUTPUT_DIR"/vllm_omni-*.whl)
test "${#wheels[@]}" -eq 1 || { echo "Expected one wheel in $OUTPUT_DIR" >&2; exit 1; }
python tools/check_wheel_package_data.py --source-root . --wheel "${wheels[0]}"
echo "Built: ${wheels[0]}"
