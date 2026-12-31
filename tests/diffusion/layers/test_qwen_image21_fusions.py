# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers import silu_residual_fusion as fusion
from vllm_omni.diffusion.layers.layernorm_scale import layernorm_scale
from vllm_omni.diffusion.layers.qk_norm_rope_pack import qk_rope_pack

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_cpu_fallback(monkeypatch):
    monkeypatch.setenv("QWEN_IMAGE21_FUSED_RESIDUAL", "1")
    monkeypatch.setenv("QWEN_IMAGE21_FUSED_SILU_MUL", "1")
    hidden, gate, update = torch.randn(3, 1, 7, 32).unbind()
    torch.testing.assert_close(fusion.residual(hidden, update, gate), hidden + gate * update)
    torch.testing.assert_close(fusion.silu_mul(gate, update), F.silu(gate) * update)
    torch.testing.assert_close(layernorm_scale(hidden, gate, 1e-6), F.layer_norm(hidden, (32,), eps=1e-6) * gate)
    assert qk_rope_pack(hidden, hidden, hidden, gate, gate, gate, gate, gate, 1e-6) is None


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(torch.version.hip is None, reason="HIP kernels only")
@torch.inference_mode()
def test_dense_hip_fusions(monkeypatch):
    monkeypatch.setenv("QWEN_IMAGE21_FUSED_RESIDUAL", "1")
    monkeypatch.setenv("QWEN_IMAGE21_FUSED_SILU_MUL", "1")
    hidden, gate, update = torch.randn(3, 1, 17, 4096, device="cuda", dtype=torch.bfloat16).unbind()
    expected = F.layer_norm(hidden, (4096,), eps=1e-6) * gate
    with patch.object(F, "layer_norm", side_effect=AssertionError("unexpected fallback")):
        torch.testing.assert_close(layernorm_scale(hidden, gate, 1e-6), expected)
    with patch.object(fusion, "_residual_fallback", side_effect=AssertionError("unexpected fallback")):
        torch.testing.assert_close(fusion.residual(hidden, update, gate), hidden + gate * update)
    with patch.object(fusion, "_silu_mul_fallback", side_effect=AssertionError("unexpected fallback")):
        torch.testing.assert_close(fusion.silu_mul(gate, update), F.silu(gate) * update)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(torch.version.hip is None, reason="HIP kernels only")
@torch.inference_mode()
def test_qk_rope_pack_with_prefix():
    query, key, value = torch.randn(1, 17, 3, 4, 128, device="cuda", dtype=torch.bfloat16).unbind(2)
    prefix_key, prefix_value = torch.randn(2, 1, 5, 4, 128, device="cuda", dtype=torch.bfloat16).unbind()
    weights = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(17, 64, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)

    def reference(inputs):
        values = inputs.float()
        normalized = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * weights
        pairs = torch.view_as_complex(normalized.float().unflatten(-1, (64, 2)))
        return torch.view_as_real(pairs * freqs[:, None, :]).flatten(-2).bfloat16()

    outputs = qk_rope_pack(query, key, value, weights, weights, freqs, prefix_key, prefix_value, 1e-6)
    assert outputs is not None
    torch.testing.assert_close(outputs[0], reference(query))
    torch.testing.assert_close(outputs[1], torch.cat([prefix_key, reference(key)], dim=1))
    torch.testing.assert_close(outputs[2], torch.cat([prefix_value, value], dim=1), atol=0, rtol=0)
