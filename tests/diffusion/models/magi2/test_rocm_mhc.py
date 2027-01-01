# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ROCm mHC opt-in, compiler dispatch and BF16 materialization contracts."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.native.mhc import MHCHandler as NativeMHCHandler
from vllm_omni.diffusion.models.magi2.layers.rocm.mhc import MHCHandler
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _inputs(device, tokens=17, hidden=65, dtype=torch.bfloat16):
    torch.manual_seed(42)
    streams = torch.randn(tokens, 4, hidden, device=device, dtype=dtype)
    branch = torch.randn(tokens, hidden, device=device, dtype=dtype)
    packed = torch.randn(tokens, 24, device=device)
    pre = (torch.tensor(0.7, device=device), torch.randn(4, device=device), packed[:, :4])
    post = torch.rand(tokens, 4, device=device, dtype=dtype)
    residual = torch.rand(tokens, 4, 4, device=device, dtype=dtype)
    return streams, branch, pre, post, residual


@pytest.mark.cpu
@pytest.mark.parametrize("enabled", [False, True])
def test_rocm_mhc_cpu_fallback_and_startup_flag(monkeypatch, enabled):
    monkeypatch.setenv("MAGI2_ROCM_MHC_STREAM_MIX", str(int(enabled)))
    handler, native = MHCHandler(4, 65), NativeMHCHandler(4, 65)
    monkeypatch.setenv("MAGI2_ROCM_MHC_STREAM_MIX", str(int(not enabled)))
    assert handler._stream_mix_enabled == enabled
    x, branch, pre, post, residual = _inputs("cpu")
    torch.testing.assert_close(handler.apply_pre(x, pre), native.apply_pre(x, pre), rtol=0, atol=0)
    torch.testing.assert_close(
        handler.hyper_connect(x, branch, post, residual),
        native.hyper_connect(x, branch, post, residual),
        rtol=0,
        atol=0,
    )


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("tokens,hidden", [(0, 65), (1, 65), (129, 3073), (3702, 3072)])
def test_rocm_mhc_supported_shapes(monkeypatch, tokens, hidden):
    monkeypatch.setenv("MAGI2_ROCM_MHC_STREAM_MIX", "1")
    handler, native = MHCHandler(4, hidden), NativeMHCHandler(4, hidden)
    x, branch, pre, post, residual = _inputs("cuda", tokens, hidden)
    with torch.inference_mode():
        torch.testing.assert_close(handler.apply_pre(x, pre), native.apply_pre(x, pre), rtol=0.02, atol=0.02)
        torch.testing.assert_close(
            handler.hyper_connect(x, branch, post, residual),
            native.hyper_connect(x, branch, post, residual),
            rtol=0.02,
            atol=0.02,
        )


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_rocm_mhc_post_rounds_both_terms_before_addition(monkeypatch):
    monkeypatch.setenv("MAGI2_ROCM_MHC_STREAM_MIX", "1")
    handler = MHCHandler(4, 65)
    x = torch.zeros(1, 4, 65, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 1
    x[:, 1] = 2**-8
    branch = torch.full((1, 65), 2**-8, device=x.device, dtype=x.dtype)
    post = torch.ones(1, 4, device=x.device, dtype=x.dtype)
    residual = torch.zeros(1, 4, 4, device=x.device, dtype=x.dtype)
    residual[..., :2] = 1
    with torch.inference_mode():
        actual = handler.hyper_connect(x, branch, post, residual)
    torch.testing.assert_close(actual, torch.ones_like(x), rtol=0, atol=0)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("case", ["disabled", "float32", "strided", "grad", "autocast"])
def test_rocm_mhc_fallback_contracts(monkeypatch, case):
    import vllm_omni.diffusion.models.magi2.layers.rocm.mhc as kernels

    monkeypatch.setenv("MAGI2_ROCM_MHC_STREAM_MIX", "0" if case == "disabled" else "1")
    handler, native = MHCHandler(4, 65), NativeMHCHandler(4, 65)
    x, branch, pre, post, residual = _inputs("cuda", dtype=torch.float32 if case == "float32" else torch.bfloat16)
    if case == "strided":
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    elif case == "grad":
        x.requires_grad_()

    class ForbiddenKernel:
        def __getitem__(self, grid):
            raise AssertionError("specialized kernel used on a fallback path")

    monkeypatch.setattr(kernels, "_flat_pre_kernel", ForbiddenKernel())
    monkeypatch.setattr(kernels, "_flat_post_kernel", ForbiddenKernel())
    with torch.autocast("cuda", enabled=case == "autocast", dtype=torch.bfloat16):
        actual_pre, expected_pre = handler.apply_pre(x, pre), native.apply_pre(x, pre)
        actual_post = handler.hyper_connect(x, branch, post, residual)
        expected_post = native.hyper_connect(x, branch, post, residual)
    torch.testing.assert_close(actual_pre, expected_pre, rtol=0, atol=0)
    torch.testing.assert_close(actual_post, expected_post, rtol=0, atol=0)
    if case == "grad":
        actual_pre.float().sum().backward()
        assert x.grad is not None


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("dynamic", [False, True])
def test_rocm_mhc_compiled_regions_keep_specialized_kernels(monkeypatch, dynamic):
    from torch._inductor.utils import run_and_get_code

    monkeypatch.setenv("MAGI2_ROCM_MHC_STREAM_MIX", "1")
    handler, native = MHCHandler(4, 65), NativeMHCHandler(4, 65)
    x, branch, pre, post, residual = _inputs("cuda", 129)

    def region(streams, branch_output, logits, post_coefficients, residual_matrix):
        return (
            handler.apply_pre(streams, logits),
            handler.hyper_connect(streams, branch_output, post_coefficients, residual_matrix),
        )

    compiled = torch.compile(region, fullgraph=True, dynamic=dynamic)
    with torch.inference_mode():
        actual, codes = run_and_get_code(compiled, x, branch, pre, post, residual)
        expected = (native.apply_pre(x, pre), native.hyper_connect(x, branch, post, residual))
    code = "\n".join(codes)
    assert "_flat_pre_kernel" in code
    assert "_flat_post_kernel" in code
    assert "extern_kernels.bmm" not in code
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, rtol=0.02, atol=0.02)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_rocm_mhc_nonfinite_streams_propagate(monkeypatch, value):
    monkeypatch.setenv("MAGI2_ROCM_MHC_STREAM_MIX", "1")
    handler, native = MHCHandler(4, 65), NativeMHCHandler(4, 65)
    x, branch, pre, post, residual = _inputs("cuda", 1)
    x[0, 0, 0] = value
    with torch.inference_mode():
        torch.testing.assert_close(
            handler.apply_pre(x, pre), native.apply_pre(x, pre), rtol=0.02, atol=0.02, equal_nan=True
        )
        torch.testing.assert_close(
            handler.hyper_connect(x, branch, post, residual),
            native.hyper_connect(x, branch, post, residual),
            rtol=0.02,
            atol=0.02,
            equal_nan=True,
        )
