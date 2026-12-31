# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HCU pointwise fusions for Qwen-Image 2.1."""

import os

import torch
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton

from vllm_omni.diffusion.layers.exact_bf16_pointwise import residual as _residual_fallback
from vllm_omni.diffusion.layers.exact_bf16_pointwise import silu_mul as _silu_mul_fallback


def _usable(switch: str) -> bool:
    return (
        HAS_TRITON
        and torch.version.hip is not None
        and os.environ.get(switch) == "1"
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
    )


if HAS_TRITON:

    @triton.jit
    def _residual_kernel(
        input_ptr,
        update_ptr,
        gate_ptr,
        output_ptr,
        elements: tl.constexpr,
        block_size: tl.constexpr,
    ):
        index = tl.program_id(0) * block_size + tl.arange(0, block_size)
        hidden = tl.load(input_ptr + index, index < elements, 0).to(tl.float32)
        update = tl.load(update_ptr + index, index < elements, 0).to(tl.float32)
        gate = tl.load(gate_ptr + index, index < elements, 0).to(tl.float32)
        product = (gate * update).to(tl.bfloat16).to(tl.float32)
        tl.store(output_ptr + index, (hidden + product).to(tl.bfloat16), index < elements)


if HAS_TRITON:

    @triton.jit
    def _silu_mul_kernel(gate_ptr, up_ptr, output_ptr, elements: tl.constexpr, block_size: tl.constexpr):
        index = tl.program_id(0) * block_size + tl.arange(0, block_size)
        gate = tl.load(gate_ptr + index, index < elements, 0).to(tl.float32)
        up = tl.load(up_ptr + index, index < elements, 0).to(tl.float32)
        activated = tl.div_rn(gate, 1.0 + tldevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
        tl.store(output_ptr + index, (activated * up).to(tl.bfloat16), index < elements)


def residual(
    hidden: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    *,
    _validated: bool = False,
) -> torch.Tensor:
    if (
        _usable("QWEN_IMAGE21_FUSED_RESIDUAL")
        and hidden.device.type == "cuda"
        and hidden.dtype == torch.bfloat16
        and hidden.ndim == 3
        and hidden.shape[0] == 1
        and hidden.numel() > 0
        and update.shape == hidden.shape
        and gate.shape == hidden.shape
        and all(
            t.is_contiguous() and t.dtype == hidden.dtype and t.device == hidden.device for t in (hidden, update, gate)
        )
    ):
        output = torch.empty_like(hidden)
        _residual_kernel[(triton.cdiv(hidden.numel(), 1024),)](
            hidden,
            update,
            gate,
            output,
            hidden.numel(),
            1024,
            enable_fp_fusion=False,
        )
        return output
    return _residual_fallback(hidden, update, gate, _validated=_validated)


def silu_mul(gate: torch.Tensor, up: torch.Tensor, *, _validated: bool = False) -> torch.Tensor:
    if (
        _usable("QWEN_IMAGE21_FUSED_SILU_MUL")
        and gate.device.type == "cuda"
        and gate.dtype == torch.bfloat16
        and gate.numel() > 0
        and gate.is_contiguous()
        and up.shape == gate.shape
        and up.is_contiguous()
        and up.dtype == gate.dtype
        and up.device == gate.device
    ):
        output = torch.empty_like(gate)
        _silu_mul_kernel[(triton.cdiv(gate.numel(), 2048),)](
            gate,
            up,
            output,
            gate.numel(),
            2048,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return output
    return _silu_mul_fallback(gate, up, _validated=_validated)
