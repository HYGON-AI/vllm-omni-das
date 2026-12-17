// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

#include <cstdint>

torch::Tensor qwen3_tts_topk_sample_forward(torch::Tensor topk_vals,
                                            torch::Tensor topk_indices,
                                            uint64_t seed,
                                            uint64_t offset);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("topk_sample", &qwen3_tts_topk_sample_forward,
        "Qwen3-TTS top-k values softmax sampling (HIP)");
}
