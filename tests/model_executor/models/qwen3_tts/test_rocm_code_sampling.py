# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"rocm": "MI325"}, num_cards=1),
    pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="Requires ROCm"),
]


@pytest.mark.parametrize("top_k", [1, 50, 1024, 0, 2048])
@pytest.mark.parametrize("use_uniforms", [True, False])
def test_rocm_code_sampling_matches_reference(mocker, top_k, use_uniforms):
    from vllm_omni.model_executor.models.qwen3_tts import code_predictor_sampling
    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code_predictor_vllm import (
        Qwen3TTSTalkerCodePredictorForConditionalGenerationVLLM as Predictor,
    )

    device = current_omni_platform.get_torch_device()
    predictor = Predictor.__new__(Predictor)
    torch.nn.Module.__init__(predictor)
    kernel = mocker.spy(code_predictor_sampling, "sample_code_topk_gumbel")
    generator = torch.Generator(device=device).manual_seed(42)
    logits = torch.randn(8, 2048, generator=generator, device=device, dtype=torch.bfloat16)
    logits[0].zero_()
    logits[1].fill_(-torch.inf)
    uniforms = torch.rand(8, 15, 2048, generator=generator, device=device)[:, 7] if use_uniforms else None
    state = generator.get_state()
    predictor._fused_sampling = False
    expected = predictor._sample_per_call(logits, 1 / 0.9, top_k, generator, uniforms)
    expected_state = generator.get_state()
    generator.set_state(state)
    predictor._fused_sampling = True
    actual = predictor._sample_per_call(logits, 1 / 0.9, top_k, generator, uniforms)
    assert kernel.call_count == int(use_uniforms and 0 < top_k <= 1024)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(generator.get_state(), expected_state)
