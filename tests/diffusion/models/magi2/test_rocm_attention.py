# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm FA dispatch, native sink semantics and reference fallbacks."""

import ast
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.utils import fa
from vllm_omni.diffusion.models.magi2.layers.native.attention_ops import (
    varlen_attention_with_sink as reference_attention,
)
from vllm_omni.diffusion.models.magi2.layers.rocm import attention_ops as ops
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
@pytest.mark.parametrize("backend", ["aiter", "top_level", "submodule", "missing"])
def test_discovery_preserves_aiter_priority_without_sparse_dependency(backend):
    tree = ast.parse(Path(fa.__file__).read_text())
    branch = next(
        node
        for node in tree.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "current_omni_platform.is_rocm()"
    )
    aiter_func, vendor_func = Mock(), Mock()

    def importing(name, globals=None, locals=None, fromlist=(), level=0):
        module = ModuleType(name)
        if name == "vllm._aiter_ops":
            module.is_aiter_found_and_supported = lambda: backend == "aiter"
        elif name == "aiter" and backend == "aiter":
            module.flash_attn_func = module.flash_attn_varlen_func = aiter_func
        elif name == "flash_attn" and backend == "top_level":
            module.flash_attn_func = module.flash_attn_varlen_func = vendor_func
        elif name == "flash_attn.flash_attn_interface" and backend == "submodule":
            module.flash_attn_func = module.flash_attn_varlen_func = vendor_func
        else:
            raise ImportError(name)
        return module

    platform = Mock()
    platform.is_rocm.return_value = True
    platform.get_device_capability.return_value = Mock(major=9, minor=4)
    namespace = dict(current_omni_platform=platform, flash_attn_func=None, flash_attn_varlen_func=None, IS_AITER=False)
    namespace["_bind_flash_attn_2"] = fa._bind_flash_attn_2
    with patch("builtins.__import__", importing):
        exec(compile(ast.Module(body=[branch], type_ignores=[]), "<rocm-discovery>", "exec"), namespace)
    expected = aiter_func if backend == "aiter" else None if backend == "missing" else vendor_func
    assert namespace["flash_attn_varlen_func"] is expected
    assert namespace["flash_attn_func"] is expected
    assert namespace["IS_AITER"] == (backend == "aiter")


@pytest.mark.cpu
def test_host_fallback_never_calls_flash_attention(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("CPU must use reference"))
    monkeypatch.setattr(fa, "flash_attn_varlen_func", forbidden)
    q = torch.randn(5, 4, 8)
    k, v = torch.randn(7, 2, 8), torch.randn(7, 2, 8)
    kwargs = dict(cu_seqlens_q=torch.tensor([0, 2, 5]), cu_seqlens_k=torch.tensor([0, 3, 7]), sink=torch.randn(2, 4))
    torch.testing.assert_close(
        ops.varlen_attention_with_sink(q, k, v, **kwargs), reference_attention(q, k, v, **kwargs)
    )
    forbidden.assert_not_called()


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("sinks", [0, 2])
def test_varlen_gqa_sink_matches_reference(monkeypatch, dtype, kv_heads, sinks):
    assert fa.flash_attn_varlen_func is not None, "ROCm test environment requires FlashAttention"
    real = fa.flash_attn_varlen_func
    called = Mock(wraps=real)
    monkeypatch.setattr(fa, "flash_attn_varlen_func", called)
    torch.manual_seed(42)
    q = torch.randn(12, 4, 64, device="cuda", dtype=dtype)
    k = torch.randn(16, kv_heads, 64, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    kwargs = dict(
        cu_seqlens_q=torch.tensor([0, 5, 12]),
        cu_seqlens_k=torch.tensor([0, 9, 16]),
        sink=torch.randn(sinks, 4, device="cuda", dtype=dtype) if sinks else None,
    )
    with torch.inference_mode():
        expected = reference_attention(q, k, v, **kwargs)
        actual = ops.varlen_attention_with_sink(q, k, v, **kwargs)
    if sinks and not fa.IS_AITER:
        called.assert_not_called()
    else:
        called.assert_called_once()
        assert called.call_args.kwargs["return_attn_probs"] is fa.IS_AITER
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("reason", ["missing", "softcap", "float32", "empty", "fa2_sink"])
def test_unsupported_inputs_keep_reference(monkeypatch, reason):
    monkeypatch.setattr(fa, "IS_AITER", reason != "fa2_sink")
    forbidden = Mock(side_effect=AssertionError("fallback must not call FA"))
    monkeypatch.setattr(fa, "flash_attn_varlen_func", None if reason == "missing" else forbidden)
    dtype = torch.float32 if reason == "float32" else torch.bfloat16
    count = 0 if reason == "empty" else 5
    q = torch.randn(count, 2, 64, device="cuda", dtype=dtype)
    k, v = torch.randn(7, 1, 64, device="cuda", dtype=dtype), torch.randn(7, 1, 64, device="cuda", dtype=dtype)
    kwargs = dict(
        cu_seqlens_q=torch.tensor([0, count]),
        cu_seqlens_k=torch.tensor([0, 7]),
        softcap=2.0 if reason == "softcap" else -1.0,
        sink=torch.ones(1, 2, device="cuda") if reason == "fa2_sink" else None,
    )
    with torch.inference_mode():
        torch.testing.assert_close(
            ops.varlen_attention_with_sink(q, k, v, **kwargs), reference_attention(q, k, v, **kwargs), atol=0, rtol=0
        )
    forbidden.assert_not_called()


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_model_selects_source_implementation_without_launcher():
    from vllm_omni.diffusion.models.magi2 import attention, layers

    assert layers.varlen_attention_with_sink is ops.varlen_attention_with_sink
    assert attention.varlen_attention_with_sink is ops.varlen_attention_with_sink


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("is_aiter", [False, True])
def test_explicit_bounds_and_determinism_are_forwarded(monkeypatch, deterministic, is_aiter):
    monkeypatch.setattr(fa, "IS_AITER", is_aiter)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", str(int(deterministic)))
    q = torch.zeros(5, 2, 64, device="cuda", dtype=torch.bfloat16)
    output = torch.ones_like(q)
    kernel = Mock(return_value=(output, torch.zeros(2, 5, device="cuda"), None) if is_aiter else output)
    monkeypatch.setattr(fa, "flash_attn_varlen_func", kernel)
    monkeypatch.setattr(torch, "diff", Mock(side_effect=AssertionError("known bounds must avoid scalar discovery")))
    bounds = torch.tensor([0, 5], dtype=torch.int64)
    out = ops.varlen_attention_with_sink(
        q, q, q, cu_seqlens_q=bounds, cu_seqlens_k=bounds, max_seqlen_q=5, max_seqlen_k=5
    )
    kernel.assert_called_once()
    args, kwargs = kernel.call_args
    assert args[3].device == q.device and args[3].dtype == torch.int32
    assert args[4].is_contiguous() and args[5:7] == (5, 5)
    assert kwargs["deterministic"] == deterministic
    assert kwargs["return_attn_probs"] is is_aiter
    assert kwargs["dropout_p"] == 0.0 and not kwargs["causal"]
    torch.testing.assert_close(out, torch.ones_like(q))


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="requires ROCm")
def test_kernel_failure_propagates(monkeypatch):
    monkeypatch.setattr(fa, "flash_attn_varlen_func", Mock(side_effect=RuntimeError("FA kernel failed")))
    q = torch.zeros(5, 2, 64, device="cuda", dtype=torch.bfloat16)
    bounds = torch.tensor([0, 5])
    with pytest.raises(RuntimeError, match="FA kernel failed"):
        ops.varlen_attention_with_sink(
            q, q, q, cu_seqlens_q=bounds, cu_seqlens_k=bounds, max_seqlen_q=5, max_seqlen_k=5
        )
