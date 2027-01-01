# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Opt-in four-stream BF16 contractions for MAGI-2 on ROCm.

Flat channel scheduling adapted from SandAI's Apache-2.0 preview_mhc_flat.
Keep vLLM-Omni's separately rounded residual and branch terms in post mix.
Coefficient preparation and Sinkhorn remain owned by the native handler.
"""

from __future__ import annotations

import os

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from ...common_layers import MHCTensorTuple
from ..native.mhc import MHCHandler as NativeMHCHandler


@triton.jit
def _flat_pre_kernel(x, coefficients, output, tokens: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    token = index // hidden
    channel = index % hidden
    valid = index < tokens * hidden
    v0 = tl.load(x + (token * 4) * hidden + channel, valid, 0).to(tl.float32)
    v1 = tl.load(x + (token * 4 + 1) * hidden + channel, valid, 0).to(tl.float32)
    v2 = tl.load(x + (token * 4 + 2) * hidden + channel, valid, 0).to(tl.float32)
    v3 = tl.load(x + (token * 4 + 3) * hidden + channel, valid, 0).to(tl.float32)
    h0 = tl.load(coefficients + token * 4, valid, 0).to(tl.float32)
    h1 = tl.load(coefficients + token * 4 + 1, valid, 0).to(tl.float32)
    h2 = tl.load(coefficients + token * 4 + 2, valid, 0).to(tl.float32)
    h3 = tl.load(coefficients + token * 4 + 3, valid, 0).to(tl.float32)
    # Four-term tree, with BF16 operands and FP32 products/accumulation.
    result = (v0 * h0 + v2 * h2) + (v1 * h1 + v3 * h3)
    tl.store(output + index, result, valid)


@triton.jit
def _flat_post_kernel(x, branch, post, matrix, output, tokens: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    token = index // hidden
    channel = index % hidden
    valid = index < tokens * hidden
    x0 = tl.load(x + token * 4 * hidden + channel, valid, 0).to(tl.float32)
    x1 = tl.load(x + (token * 4 + 1) * hidden + channel, valid, 0).to(tl.float32)
    x2 = tl.load(x + (token * 4 + 2) * hidden + channel, valid, 0).to(tl.float32)
    x3 = tl.load(x + (token * 4 + 3) * hidden + channel, valid, 0).to(tl.float32)
    value = tl.load(branch + index, valid, 0).to(tl.float32)
    for stream in tl.static_range(4):
        r0 = tl.load(matrix + token * 16 + stream * 4, valid, 0).to(tl.float32)
        r1 = tl.load(matrix + token * 16 + stream * 4 + 1, valid, 0).to(tl.float32)
        r2 = tl.load(matrix + token * 16 + stream * 4 + 2, valid, 0).to(tl.float32)
        r3 = tl.load(matrix + token * 16 + stream * 4 + 3, valid, 0).to(tl.float32)
        weight = tl.load(post + token * 4 + stream, valid, 0).to(tl.float32)
        mixed = ((x0 * r0 + x1 * r1) + x2 * r2) + x3 * r3
        # Native materializes both einsum outputs before the final addition.
        mixed = mixed.to(output.dtype.element_ty).to(tl.float32)
        scaled = (value * weight).to(output.dtype.element_ty).to(tl.float32)
        tl.store(output + (token * 4 + stream) * hidden + channel, mixed + scaled, valid)


def _supported(tensors: tuple[torch.Tensor, ...]) -> bool:
    first = tensors[0]
    return (
        HAS_TRITON
        and first.is_cuda
        and first.dtype == torch.bfloat16
        and not torch.is_autocast_enabled(first.device.type)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        and all(t.dtype == first.dtype and t.device == first.device and t.is_contiguous() for t in tensors)
    )


class MHCHandler(NativeMHCHandler):
    """Enable specialized stream mixing at construction, including compiled regions."""

    def __init__(
        self,
        num_streams: int,
        hidden_size: int,
        *,
        sinkhorn_iterations: int = 20,
        sinkhorn_epsilon: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            num_streams,
            hidden_size,
            sinkhorn_iterations=sinkhorn_iterations,
            sinkhorn_epsilon=sinkhorn_epsilon,
            dtype=dtype,
        )
        self._stream_mix_enabled = os.environ.get("MAGI2_ROCM_MHC_STREAM_MIX", "0") == "1"

    def apply_pre(
        self,
        streams: torch.Tensor,
        alpha_bias_logits: MHCTensorTuple,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if not self._stream_mix_enabled or self.num_streams != 4:
            return super().apply_pre(streams, alpha_bias_logits, out_dtype=out_dtype)
        self._check_multi(streams)
        alpha, bias, logits = alpha_bias_logits
        coefficients = torch.sigmoid(alpha * self.matmul_scale * logits + bias.unsqueeze(0))
        coefficients = coefficients.to(out_dtype or streams.dtype)
        if not (
            coefficients.shape == streams.shape[:2]
            and _supported((streams, coefficients))
            and not (torch.is_grad_enabled() and any(t.requires_grad for t in alpha_bias_logits))
        ):
            return torch.einsum("tn,tnc->tc", coefficients, streams)
        tokens, _, hidden = streams.shape
        output = torch.empty((tokens, hidden), dtype=streams.dtype, device=streams.device)
        if output.numel():
            _flat_pre_kernel[(triton.cdiv(tokens * hidden, 512),)](
                streams, coefficients, output, tokens, hidden, 512, num_warps=4, enable_fp_fusion=False
            )
        return output

    def hyper_connect(
        self,
        residual_streams: torch.Tensor,
        branch_output: torch.Tensor,
        post_coefficients: torch.Tensor,
        residual_matrix: torch.Tensor,
    ) -> torch.Tensor:
        self._check_multi(residual_streams)
        tensors = (residual_streams, branch_output, post_coefficients, residual_matrix)
        if not (
            self._stream_mix_enabled
            and self.num_streams == 4
            and residual_streams.shape == (residual_streams.shape[0], 4, self.hidden_size)
            and branch_output.shape == (residual_streams.shape[0], self.hidden_size)
            and post_coefficients.shape == residual_streams.shape[:2]
            and residual_matrix.shape == (residual_streams.shape[0], 4, 4)
            and _supported(tensors)
        ):
            return super().hyper_connect(*tensors)
        output = torch.empty_like(residual_streams)
        tokens, _, hidden = residual_streams.shape
        if output.numel():
            _flat_post_kernel[(triton.cdiv(tokens * hidden, 1024),)](
                *tensors, output, tokens, hidden, 1024, num_warps=4, enable_fp_fusion=False
            )
        return output
