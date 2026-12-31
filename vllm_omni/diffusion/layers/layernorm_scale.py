# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HIP LayerNorm-scale fusion.

The reduction tree can differ from ATen. Keeping the intermediate BF16 cast
does not imply bitwise equality; validate on the target device before use.
Measured bit-identical to `F.layer_norm(x) * scale` on BW1000 (gfx936).
"""

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _native_reciprocal(value):
        # The installed gfx936 ATen binary uses the approximate hardware
        # reciprocal, not an IEEE division or a compile-time folded 1/n.
        return tl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1",
            constraints="=v,v",
            args=[value],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _welford_merge(mean, m2, count, other_mean, other_m2, other_count):
        # Match the installed binary's weighted mean (not upstream main's
        # newer incremental-mean expression) and its FMA contraction.
        total = count + other_count
        delta = mean - other_mean
        reciprocal = _native_reciprocal(total)
        fraction = count * reciprocal
        other_fraction = other_count * reciprocal
        merged_mean = tl.fma(other_mean, other_fraction, mean * fraction)
        merged_m2 = tl.fma(delta * delta * other_count, fraction, other_m2 + m2)
        return merged_mean, merged_m2, total

    @triton.jit
    def _vectorized_welford_stats(x_ptr, row, eps: tl.constexpr, width: tl.constexpr):
        # Match the vectorized 256-thread / vec_size=4 traversal and the
        # arithmetic seen in the installed gfx936 binary. GPU validation
        # remains required for each supported runtime build.
        lane = tl.arange(0, 256)
        mean = tl.full((256,), 0, tl.float32)
        m2 = tl.full((256,), 0, tl.float32)
        count = tl.full((256,), 0, tl.float32)
        for group in tl.static_range(width // 1024):
            for element in tl.static_range(4):
                offset = row * width + group * 1024 + lane * 4 + element
                x = tl.load(x_ptr + offset).to(tl.float32)
                count = count + 1.0
                delta = x - mean
                mean = tl.fma(delta, _native_reciprocal(count), mean)
                if element < 2:
                    m2 = tl.fma(delta, x - mean, m2)
                else:
                    # Native emits packed multiplies followed by separate
                    # adds for the last two elements of each vec4 load.
                    m2 = m2 + delta * (x - mean)
        for shift in tl.static_range(6):
            distance = 32 >> shift
            neighbor = (lane // 64) * 64 + tl.minimum(lane % 64 + distance, 63)
            mean, m2, count = _welford_merge(
                mean,
                m2,
                count,
                tl.gather(mean, neighbor, 0),
                tl.gather(m2, neighbor, 0),
                tl.gather(count, neighbor, 0),
            )
        for shift in tl.static_range(2):
            distance = 2 >> shift
            neighbor = tl.minimum(lane // 64 + distance, 3) * 64
            merged_mean, merged_m2, merged_count = _welford_merge(
                mean,
                m2,
                count,
                tl.gather(mean, neighbor, 0),
                tl.gather(m2, neighbor, 0),
                tl.gather(count, neighbor, 0),
            )
            mean = tl.where(lane // 64 < distance, merged_mean, mean)
            m2 = tl.where(lane // 64 < distance, merged_m2, m2)
            count = tl.where(lane // 64 < distance, merged_count, count)
        first = tl.full((1,), 0, tl.int32)
        mean = tl.gather(mean, first, 0)
        variance = tl.gather(m2, first, 0) / width
        rstd = tl.rsqrt(variance + eps)
        return mean, rstd

    @triton.jit
    def _layernorm_scale_kernel(
        x_ptr,
        scale_ptr,
        out_ptr,
        eps: tl.constexpr,
        width: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, width)
        offset = row * width + col
        x = tl.load(x_ptr + offset).to(tl.float32)
        mean, rstd = _vectorized_welford_stats(x_ptr, row, eps, width)
        centered = x - mean
        normalized = (centered * rstd).to(tl.bfloat16).to(tl.float32)
        scale = tl.load(scale_ptr + offset).to(tl.float32)
        tl.store(out_ptr + offset, (normalized * scale).to(tl.bfloat16))


def layernorm_scale(hidden: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """Fuse only dense 4096-channel HIP inference; all other inputs use ATen.

    Scale is already prepared as 1 + modulation. No broadcasting, residual,
    affine parameters, or in-place writes are introduced by this operator.
    """
    if (
        HAS_TRITON
        and torch.version.hip is not None
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and hidden.device.type == "cuda"
        and hidden.dtype == torch.bfloat16
        and hidden.ndim == 3
        and hidden.shape[0] == 1
        and hidden.shape[-1] == 4096
        and hidden.numel() > 0
        and hidden.is_contiguous()
        and scale.shape == hidden.shape
        and scale.is_contiguous()
        and scale.dtype == hidden.dtype
        and scale.device == hidden.device
    ):
        output = torch.empty_like(hidden)
        _layernorm_scale_kernel[(hidden.numel() // 4096,)](
            hidden, scale, output, eps, 4096, num_warps=4, enable_fp_fusion=False
        )
        return output
    return F.layer_norm(hidden, (hidden.shape[-1],), eps=eps) * scale
