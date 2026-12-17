#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_ROCM_USE_AITER_MOE=1
export VLLM_ROCM_USE_AITER=1
python ./end2end.py \
  --model /root/workspace/HunyuanImage-3 \
  --modality text2img \
  --deploy-config ./hunyuan_image3_dit.yaml \
  --height 1024 --width 1024 \
  --prompts "A cinematic portrait of an astronaut in a greenhouse"
