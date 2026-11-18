# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import inspect
from functools import wraps
from unittest.mock import Mock, patch

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.qwen35_conv import _CausalConvDispatch, configure_qwen35_causal_conv
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _wrapped(reference, implementation):
    @wraps(reference)
    def optimized(*args, **kwargs):
        return implementation(*args, **kwargs)

    return optimized


@pytest.mark.cpu
def test_host_uses_reference_and_rejects_packed_sequences():
    def reference(x, **kw):
        return x + 1

    forbidden = Mock(side_effect=AssertionError("host must not launch extension"))
    dispatch = _CausalConvDispatch(_wrapped(reference, forbidden))
    torch.testing.assert_close(dispatch(torch.ones(2)), torch.full((2,), 2.0))
    with pytest.raises(ValueError, match="packed sequences"):
        dispatch(torch.ones(2), seq_idx=torch.zeros(2))
    forbidden.assert_not_called()


@pytest.mark.cpu
def test_other_platforms_keep_original_encoder(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    model = torch.nn.Linear(2, 2)
    before = model.forward.__func__
    assert configure_qwen35_causal_conv(model) == 0
    assert model.forward.__func__ is before


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_only_missing_image_is_cached():
    reference = Mock(side_effect=lambda x: x + 1)
    reference.__name__ = "reference"
    missing = Mock(side_effect=RuntimeError("no kernel image is available for execution on the device"))
    dispatch = _CausalConvDispatch(_wrapped(reference, missing))
    x = torch.ones(2, device="cuda")
    for _ in range(2):
        torch.testing.assert_close(dispatch(x), x + 1)
    missing.assert_called_once()
    assert reference.call_count == 2


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("error", ["out of memory", "invalid shape", "kernel launch failed"])
def test_other_execution_errors_propagate(error):
    reference = Mock()
    reference.__name__ = "reference"
    candidate = Mock(side_effect=RuntimeError(error))
    dispatch = _CausalConvDispatch(_wrapped(reference, candidate))
    with pytest.raises(RuntimeError, match=error):
        dispatch(torch.ones(2, device="cuda"))
    reference.assert_not_called()
    assert not dispatch.reference_devices


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_convolution_matches_unwrapped_reference(dtype):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35

    torch.manual_seed(42)
    x = torch.randn(2, 8, 11, device="cuda", dtype=dtype)
    weight = torch.randn(8, 4, device="cuda", dtype=dtype)
    candidate = qwen35.causal_conv1d_fn
    dispatch = _CausalConvDispatch(candidate)
    with torch.inference_mode():
        expected = inspect.unwrap(candidate)(x, weight, activation="silu")
        actual = dispatch(x, weight, activation="silu")
        repeated = dispatch(x, weight, activation="silu")
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(repeated, actual, rtol=0, atol=0)
    assert qwen35.causal_conv1d_fn is candidate


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_instance_binding_keeps_globals_weights_and_gdn_outputs():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    torch.manual_seed(42)
    config = Qwen3_5TextConfig(
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
    )
    model = qwen35.Qwen3_5GatedDeltaNet(config, 0).to(device="cuda", dtype=torch.bfloat16).eval()
    untouched = qwen35.Qwen3_5GatedDeltaNet(config, 0)
    original_forward = untouched.forward.__func__
    original_conv = qwen35.causal_conv1d_fn
    keys = set(model.state_dict())
    assert configure_qwen35_causal_conv(model) == 1
    assert configure_qwen35_causal_conv(model) == 0
    assert untouched.forward.__func__ is original_forward
    assert qwen35.Qwen3_5GatedDeltaNet.forward is original_forward
    assert qwen35.causal_conv1d_fn is original_conv
    x = torch.randn(2, 11, 32, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        actual = model(x)
        with patch.object(qwen35, "causal_conv1d_fn", inspect.unwrap(original_conv)):
            expected = original_forward(model, x)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    assert set(model.state_dict()) == keys
    assert qwen35.causal_conv1d_fn is original_conv


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_real_update_matches_output_and_mutated_state():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35

    torch.manual_seed(42)
    x = torch.randn(2, 8, 1, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(2, 8, 4, device="cuda", dtype=torch.bfloat16)
    reference_state = state.clone()
    weight = torch.randn(8, 4, device="cuda", dtype=torch.bfloat16)
    candidate = qwen35.causal_conv1d_update
    dispatch = _CausalConvDispatch(candidate)
    with torch.inference_mode():
        expected = inspect.unwrap(candidate)(x, reference_state, weight, activation="silu")
        actual = dispatch(x, state, weight, activation="silu")
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(state, reference_state, rtol=0, atol=0)
