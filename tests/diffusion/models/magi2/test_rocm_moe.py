# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm experts preserve native routing/storage and BF16 rounding boundaries."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoE as NativeMoE,
)
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoEConfig,
)
from vllm_omni.diffusion.models.magi2.layers.rocm.mh_moe import Magi2MultiHeadMoE
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _models(device, dtype, d_head=64, d_expert=64):
    torch.manual_seed(42)
    config = Magi2MultiHeadMoEConfig(
        hidden_size=2 * d_head,
        num_heads=2,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=d_expert,
        params_dtype=dtype,
    )
    expected = NativeMoE(config).to(device=device)
    actual = Magi2MultiHeadMoE(config).to(device=device)
    with torch.no_grad():
        for p in expected.parameters():
            p.normal_(std=0.05)
        actual.load_state_dict(expected.state_dict())
    return expected, actual


@pytest.mark.cpu
def test_cpu_fallback_keeps_native_outputs_and_state_dict():
    expected, actual = _models("cpu", torch.float32, d_head=8, d_expert=16)
    x = torch.randn(17, 16)
    with torch.inference_mode():
        torch.testing.assert_close(actual(x), expected(x), rtol=0, atol=0)
    assert actual.state_dict().keys() == expected.state_dict().keys()


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("tokens,d_head,d_expert", [(1, 64, 64), (17, 64, 64), (128, 256, 1280)])
def test_fused_experts_match_native(monkeypatch, deterministic, tokens, d_head, d_expert):
    monkeypatch.setenv("MAGI2_DETERMINISTIC", str(int(deterministic)))
    expected, actual = _models("cuda", torch.bfloat16, d_head, d_expert)
    x = torch.randn(tokens, 2 * d_head, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.inference_mode():
        # The exact same router remains in use, including expert-selection ties.
        ref_routes = expected._route(x.view(tokens, 2, d_head))
        routes = actual._route(x.view(tokens, 2, d_head))
        for ref, got in zip(ref_routes, routes, strict=True):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
        ref = expected(x)
        got = actual(x)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=0.03, atol=0.003)
    nrmse = ((got.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt()
    assert nrmse.item() < 0.005


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("dtype,d_head,d_expert", [(torch.float32, 64, 64), (torch.bfloat16, 8, 16)])
def test_unsupported_shapes_and_dtypes_keep_reference(dtype, d_head, d_expert):
    expected, actual = _models("cuda", dtype, d_head, d_expert)
    x = torch.randn(13, 2 * d_head, device="cuda", dtype=dtype)
    with torch.inference_mode():
        torch.testing.assert_close(actual(x), expected(x), rtol=0, atol=0)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_platform_selects_rocm_experts():
    from vllm_omni.diffusion.models.magi2 import layers

    assert layers.Magi2MultiHeadMoE is Magi2MultiHeadMoE


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_projection_rounding_is_preserved():
    from vllm_omni.diffusion.models.magi2.layers.cuda.fused_moe_kernels import triton_mh_moe_forward
    from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import torch_mh_moe_forward

    x = torch.zeros(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    x[:, :, :2] = 1
    gate = torch.zeros(1, 64, 64, device="cuda", dtype=torch.bfloat16)
    gate[:, 0, 0] = 1
    gate[:, 1, 0] = 2**-8
    down = torch.zeros_like(gate)
    down[:, 0, :] = 1
    ids = torch.tensor([0], device="cuda", dtype=torch.int32)
    probs = torch.tensor([1.0], device="cuda")
    offsets = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    with torch.inference_mode():
        ref = torch_mh_moe_forward(x, ids, probs, offsets, gate, gate, down)
        got = triton_mh_moe_forward(x, ids, probs, offsets, gate, gate, down, preserve_eager_rounding=True)
        unrounded = triton_mh_moe_forward(x, ids, probs, offsets, gate, gate, down)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    assert not torch.equal(unrounded, ref)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("tokens,experts", [(0, 4), (37, 7), (4096, 256)])
def test_route_layout_avoids_bincount(monkeypatch, tokens, experts):
    from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import global_sort_routes as reference
    from vllm_omni.diffusion.models.magi2.layers.rocm.mh_moe import global_sort_routes

    torch.manual_seed(42)
    indices = torch.randint(experts, (3, tokens, 2), device="cuda")
    probabilities = torch.rand(3, tokens, 2, device="cuda", dtype=torch.bfloat16)
    expected = reference(probabilities, indices, experts)
    if tokens:
        # bincount synchronizes to discover its output size, even with minlength.
        # Known expert bounds let the optimized layout avoid that discovery.
        monkeypatch.setattr(torch, "bincount", lambda *a, **kw: pytest.fail("unexpected size discovery"))
    actual = global_sort_routes(probabilities, indices, experts)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
