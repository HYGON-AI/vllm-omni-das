# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm packed FlashAttention with MAGI-2's native sink correction."""

from __future__ import annotations

import os

import torch

from vllm_omni.diffusion.attention.backends.utils import fa

from ..native.attention_ops import correct_out_lse_with_sink
from ..native.attention_ops import varlen_attention_with_sink as reference_attention


def varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use discovered ROCm FA for supported inputs, retaining a reference path.

    Positive softcap is intentionally kept on the reference path: the HCU
    wheel's softcap output has not passed MAGI-2 numerical validation.
    """
    if (
        not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or q.numel() == 0
        or k.numel() == 0
        or softcap > 0
        or fa.flash_attn_varlen_func is None
        or (not fa.IS_AITER and sink is not None and sink.numel() > 0)
    ):
        return reference_attention(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softcap=softcap,
            sink=sink,
        )
    if max_seqlen_q is None:
        max_seqlen_q = int(torch.diff(cu_seqlens_q).max().item())
    if max_seqlen_k is None:
        max_seqlen_k = int(torch.diff(cu_seqlens_k).max().item())
    result = fa.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous(),
        cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous(),
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        causal=False,
        softcap=0.0,
        deterministic=os.environ.get("MAGI2_DETERMINISTIC", "0") == "1",
        return_attn_probs=fa.IS_AITER,
    )
    if not fa.IS_AITER:
        return result
    out, lse, _ = result
    return correct_out_lse_with_sink(out, lse, sink)[0]


__all__ = ["varlen_attention_with_sink"]
