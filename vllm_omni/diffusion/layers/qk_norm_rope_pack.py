# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HIP BF16 QK normalization, RoPE and prefix KV packing for eager decode.

Returns fresh buffers without mutating inputs or cached K/V. The arithmetic
order matches the validated gfx936 runtime.
"""

import logging

import torch
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton

logger = logging.getLogger(__name__)

# One warning per distinct reason. This runs every decode step, so repeating
# the message would flood the log.
_warned_reasons: set[str] = set()


def _bail(reason: str):
    """Fall back to eager, reporting the reason once per process."""
    if reason not in _warned_reasons:
        _warned_reasons.add(reason)
        logger.warning(
            "qk_norm_rope_pack disabled (%s); falling back to eager RMSNorm+RoPE. "
            "Any A/B run with QWEN_IMAGE21_QK_ROPE_PACK=1 will measure the "
            "eager path in this configuration.",
            reason,
        )
    return None


if HAS_TRITON:

    @triton.jit
    def _rotate(real, imag, cosine, sine, complex_index):
        # Match gfx936 ATen's different FMA order on every fourth vec4 item.
        fourth = (complex_index // 128) % 4 == 3
        rr = tl.where(fourth, tl.fma(-imag, sine, real * cosine), tl.fma(real, cosine, -imag * sine))
        ii = tl.where(fourth, real * sine + imag * cosine, tl.fma(imag, cosine, real * sine))
        return rr, ii

    @triton.jit
    def _pack_split_vec4(x, rows: tl.constexpr):
        # [a,b,c,d] -> [[a,b],[c,d]]; split the final axis twice.
        even, odd = tl.split(tl.reshape(x, (rows, 32, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        return a, b, c, d

    @triton.jit
    def _pack_join_vec4(a, b, c, d, rows: tl.constexpr):
        return tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (rows, 128))

    @triton.jit
    def _qk_rope_pack_vector_kernel(
        q,
        k,
        v,
        wq,
        wk,
        freqs,
        pk,
        pv,
        oq,
        ok,
        ov,
        sequence: tl.constexpr,
        heads: tl.constexpr,
        prefix: tl.constexpr,
        input_stride: tl.constexpr,
        pk_token_stride: tl.constexpr,
        pk_head_stride: tl.constexpr,
        pk_dim_stride: tl.constexpr,
        pv_token_stride: tl.constexpr,
        pv_head_stride: tl.constexpr,
        pv_dim_stride: tl.constexpr,
        eps: tl.constexpr,
        rows_per_block: tl.constexpr = 8,
    ):
        row = tl.program_id(0) * rows_per_block + tl.arange(0, rows_per_block)
        col = tl.arange(0, 128)
        lane = tl.arange(0, 32)
        plane = tl.program_id(1)
        token = row // heads
        head = row % heads
        valid = row[:, None] < sequence * heads
        if plane == 2:
            vi = token[:, None] * input_stride + head[:, None] * 128 + col[None, :]
            value = tl.load(v + vi, valid, 0)
            tl.store(ov + prefix * heads * 128 + row[:, None] * 128 + col[None, :], value, valid)
        else:
            if plane == 0:
                src, weight, dst = q, wq, oq
            else:
                src, weight, dst = k, wk, ok
            xi = token[:, None] * input_stride + head[:, None] * 128 + col[None, :]
            x = tl.load(src + xi, valid, 0).to(tl.float32)
            a, b, c, d = _pack_split_vec4(x, rows_per_block)
            local = ((a * a + b * b) + c * c) + d * d
            for shift in tl.static_range(5):
                neighbor = tl.broadcast_to(tl.minimum(lane + (1 << shift), 31)[None, :], (rows_per_block, 32))
                local = local + tl.gather(local, neighbor, 1)
            variance = tl.sum(tl.where(lane[None, :] == 0, local, 0.0), 1) / 128
            rrms = tldevice.rsqrt((variance + eps).to(tl.float64)).to(tl.float32)[:, None]
            weights = tl.load(weight + col).to(tl.float32)
            wa, wb, wc, wd = _pack_split_vec4(tl.reshape(weights, (1, 128)), 1)
            a = ((a * rrms).to(tl.bfloat16).to(tl.float32) * wa).to(tl.bfloat16).to(tl.float32)
            b = ((b * rrms).to(tl.bfloat16).to(tl.float32) * wb).to(tl.bfloat16).to(tl.float32)
            c = ((c * rrms).to(tl.bfloat16).to(tl.float32) * wc).to(tl.bfloat16).to(tl.float32)
            d = ((d * rrms).to(tl.bfloat16).to(tl.float32) * wd).to(tl.bfloat16).to(tl.float32)
            fi = token[:, None] * 128 + lane[None, :] * 4
            ca = tl.load(freqs + fi, valid, 0)
            sa = tl.load(freqs + fi + 1, valid, 0)
            cb = tl.load(freqs + fi + 2, valid, 0)
            sb = tl.load(freqs + fi + 3, valid, 0)
            ar, ai = _rotate(a, b, ca, sa, row[:, None] * 64 + lane[None, :] * 2)
            cr, ci = _rotate(c, d, cb, sb, row[:, None] * 64 + lane[None, :] * 2 + 1)
            output = _pack_join_vec4(ar, ai, cr, ci, rows_per_block)
            destination = row[:, None] * 128 + col[None, :]
            if plane == 1:
                destination += prefix * heads * 128
            tl.store(dst + destination, output, valid)

        # Prefix K is already normalized/rotated: copy it without reprocessing.
        if plane != 0:
            if plane == 1:
                cached, packed = pk, ok
                ts, hs, ds = pk_token_stride, pk_head_stride, pk_dim_stride
            else:
                cached, packed = pv, ov
                ts, hs, ds = pv_token_stride, pv_head_stride, pv_dim_stride
            prefix_valid = row[:, None] < prefix * heads
            pi = token[:, None] * ts + head[:, None] * hs + col[None, :] * ds
            cached_value = tl.load(cached + pi, prefix_valid, 0)
            tl.store(packed + row[:, None] * 128 + col[None, :], cached_value, prefix_valid)


def qk_rope_pack(q, k, v, wq, wk, freqs, prefix_k, prefix_v, eps):
    """Return fresh contiguous (Q, prefix+K, prefix+V), or None for fallback.

    Restricted to batch1 and equal Q/K/V head counts. Prefill, SP, FP8 caches
    and biased norms are excluded by the model caller.
    """
    if (
        not HAS_TRITON
        or torch.version.hip is None
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or q.device.type != "cuda"
        or q.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape[0] != 1
        or q.shape[-1] != 128
        or q.numel() == 0
    ):
        return _bail("unsupported q tensor or runtime")
    if any(t.shape != q.shape or t.stride() != q.stride() for t in (k, v)):
        return _bail("k/v layout differs from q")
    if q.stride(-1) != 1 or q.stride(-2) != 128 or q.stride(1) < q.shape[2] * 128:
        return _bail("q is not a dense head-major layout")
    if any(t.dtype != q.dtype for t in (k, v, wq, wk, prefix_k, prefix_v)):
        return _bail(
            "norm weight dtype differs from the qkv dtype "
            f"(q={q.dtype}, wq={wq.dtype}, wk={wk.dtype}); "
            "diffusers RMSNorm keeps weight in fp32 unless the module is cast"
        )
    if any(t.device != q.device for t in (k, v, wq, wk, prefix_k, prefix_v)):
        return _bail("input device mismatch")
    if any(w.shape != (128,) or not w.is_contiguous() for w in (wq, wk)):
        return _bail("norm weight is not a contiguous 128-element vector")
    if (
        prefix_k.ndim != 4
        or prefix_k.shape[0] != 1
        or prefix_k.shape[2:] != q.shape[2:]
        or prefix_v.shape != prefix_k.shape
        or any(stride < 0 for t in (prefix_k, prefix_v) for stride in t.stride())
    ):
        return _bail("prefix K/V shape or stride is unsupported")
    if (
        freqs.device != q.device
        or freqs.dtype != torch.complex64
        or freqs.shape != (q.shape[1], 64)
        or not freqs.is_contiguous()
    ):
        return _bail("freqs is not a contiguous complex64 (sequence, 64) tensor")
    sequence, heads, prefix = q.shape[1], q.shape[2], prefix_k.shape[1]
    oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    ok = torch.empty((1, prefix + sequence, heads, 128), device=q.device, dtype=q.dtype)
    ov = torch.empty_like(ok)
    ff = torch.view_as_real(freqs)
    _qk_rope_pack_vector_kernel[(triton.cdiv(max(sequence, prefix) * heads, 8), 3)](
        q,
        k,
        v,
        wq,
        wk,
        ff,
        prefix_k,
        prefix_v,
        oq,
        ok,
        ov,
        sequence,
        heads,
        prefix,
        q.stride(1),
        *prefix_k.stride()[1:],
        *prefix_v.stride()[1:],
        eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok, ov
