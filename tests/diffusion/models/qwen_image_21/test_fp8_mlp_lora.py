# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.lora.layers.column_parallel_linear import DiffusionColumnParallelLinearWithLoRA
from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as transformer
from vllm_omni.quantization.hygon_fp8 import HygonFp8LinearMethod

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("wrapped", ["gate_layer", "proj"])
def test_shared_fp8_input_with_dynamic_lora(monkeypatch, wrapped):
    # Substitute CPU arithmetic for the device GEMM while exercising real LoRA dispatch.
    method = Mock(spec=HygonFp8LinearMethod)
    method.apply.side_effect = lambda layer, x, bias=None: x.clone()
    method.quantize_input.side_effect = lambda layer, x, scale: x * scale
    method.apply_quantized.side_effect = lambda layer, x, activation: activation.clone()

    class Projection(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.quant_method = method
            self.bias = None
            self.gather_output = self.skip_bias_add = self.return_bias = False

        def forward(self, x):
            return self.quant_method.apply(self, x)

    monkeypatch.setattr(transformer, "ColumnParallelLinear", Projection)
    monkeypatch.setattr(transformer, "RowParallelLinear", lambda *args, **kwargs: nn.Identity())
    mlp = transformer.QwenImage21SwiGLUFeedForward(2, 2)
    x = torch.tensor([[[1.0, 2.0], [3.0, -1.0]]], dtype=torch.bfloat16)
    scale = torch.tensor([0.75, 1.5], dtype=x.dtype)
    scaled = x * scale
    baseline = F.silu(scaled) * scaled
    torch.testing.assert_close(mlp(x, modulation_scale=scale), baseline)
    method.quantize_input.assert_called_once()

    adapter = DiffusionColumnParallelLinearWithLoRA.__new__(DiffusionColumnParallelLinearWithLoRA)
    nn.Module.__init__(adapter)
    adapter.base_layer = getattr(mlp, wrapped)
    adapter.return_bias = False
    adapter.lora_a_stacked = (torch.ones(1, 1, 1, 2, dtype=x.dtype),)
    adapter.lora_b_stacked = (torch.ones(1, 1, 2, 1, dtype=x.dtype),)
    adapter._diffusion_lora_active_slices = (True,)
    setattr(mlp, wrapped, adapter)

    for enabled in (False, True, False):
        if enabled:
            adapter.resume_lora()
        else:
            adapter.suspend_lora()
        expected = F.silu(mlp.gate_layer(scaled)) * mlp.proj(scaled)
        assert torch.equal(expected, baseline) == (not enabled)
        torch.testing.assert_close(mlp(x, modulation_scale=scale), expected)
    method.quantize_input.assert_called_once()
