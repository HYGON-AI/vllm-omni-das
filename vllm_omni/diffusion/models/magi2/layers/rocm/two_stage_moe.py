# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""Bounded two-stage ROCm experts, preserving native BF16 rounding and expert-order reduction.

Adapted from SandAI MAGI-2's Apache-2.0 two-stage grouped GEMM backend.
Projection/down/probability materialization and ordered BF16 reduction follow
vllm-omni's ROCm reference; no change to routing or checkpoint storage.
"""

import math

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

SWIGLU7_ALPHA = tl.constexpr(1.702) if HAS_TRITON else 1.702
SWIGLU7_LIMIT = tl.constexpr(7.0) if HAS_TRITON else 7.0
SWIGLU7_BIAS = tl.constexpr(1.0) if HAS_TRITON else 1.0
_HIDDEN_SCRATCH_BUDGET_BYTES = 1024**3
MAX_ROUTE_OUTPUT_BYTES = 1024**3


@triton.jit
def _binary_search_expert_id(
    cu_expert_tile_counts_ptr,
    tile_id,
    num_experts: tl.constexpr,
    log2_num_experts: tl.constexpr,
):
    lo = 0
    hi = num_experts
    for _ in tl.static_range(0, log2_num_experts + 1):
        mid = (lo + hi + 1) // 2
        below = tl.load(cu_expert_tile_counts_ptr + mid) <= tile_id
        lo = tl.where(below, mid, lo)
        hi = tl.where(below, hi, mid - 1)
    return lo


@triton.jit
def _mh_moe_tile_metadata_kernel(
    expert_offsets_ptr,
    cu_expert_tile_counts_ptr,
    tile_expert_ids_ptr,
    tile_token_starts_ptr,
    tile_token_ends_ptr,
    num_experts: tl.constexpr,
    log2_num_experts: tl.constexpr,
    block_t: tl.constexpr,
):
    tile_id = tl.program_id(0)
    total_tiles = tl.load(cu_expert_tile_counts_ptr + num_experts)
    if tile_id >= total_tiles:
        tl.store(tile_expert_ids_ptr + tile_id, -1)
        return
    expert_id = _binary_search_expert_id(cu_expert_tile_counts_ptr, tile_id, num_experts, log2_num_experts)
    tile_in_expert = tile_id - tl.load(cu_expert_tile_counts_ptr + expert_id)
    token_start = tl.load(expert_offsets_ptr + expert_id) + tile_in_expert * block_t
    expert_end = tl.load(expert_offsets_ptr + expert_id + 1)
    tl.store(tile_expert_ids_ptr + tile_id, expert_id)
    tl.store(tile_token_starts_ptr + tile_id, token_start)
    tl.store(tile_token_ends_ptr + tile_id, expert_end)


@triton.jit
def _mh_moe_stage1_kernel(
    x_ptr,
    wg_ptr,
    wu_ptr,
    hidden_ptr,
    gather_ids_ptr,
    tile_expert_ids_ptr,
    tile_token_starts_ptr,
    tile_token_ends_ptr,
    tile_base,
    stride_x_s,
    stride_x_h,
    stride_x_dh,
    stride_wg_ne,
    stride_wg_dh,
    stride_wg_de,
    stride_wu_ne,
    stride_wu_dh,
    stride_wu_de,
    stride_hidden_tile,
    stride_hidden_t,
    stride_hidden_de,
    d_head: tl.constexpr,
    d_expert: tl.constexpr,
    num_heads: tl.constexpr,
    num_experts: tl.constexpr,
    block_t: tl.constexpr,
    block_de: tl.constexpr,
    block_dh: tl.constexpr,
):
    local_tile_id = tl.program_id(0)
    de_block_id = tl.program_id(1)
    tile_id = tile_base + local_tile_id

    expert_id = tl.load(tile_expert_ids_ptr + tile_id)
    if expert_id < 0:
        return
    expert_id_i64 = expert_id.to(tl.int64)
    head_id = expert_id // (num_experts // num_heads)
    token_start = tl.load(tile_token_starts_ptr + tile_id)
    expert_end = tl.load(tile_token_ends_ptr + tile_id)

    t_offs = tl.arange(0, block_t)
    dh_offs = tl.arange(0, block_dh)
    de_offs = de_block_id * block_de + tl.arange(0, block_de)
    sorted_pos = token_start + t_offs
    token_mask = sorted_pos < expert_end
    de_mask = de_offs < d_expert
    gather_ids = tl.load(gather_ids_ptr + sorted_pos, mask=token_mask, other=0).to(tl.int64)
    x_base = gather_ids * stride_x_s + head_id * stride_x_h

    gate_acc = tl.zeros((block_t, block_de), dtype=tl.float32)
    up_acc = tl.zeros((block_t, block_de), dtype=tl.float32)
    for dh_start in tl.static_range(0, d_head, block_dh):
        current_dh = dh_start + dh_offs
        x = tl.load(
            x_ptr + x_base[:, None] + current_dh[None, :] * stride_x_dh,
            mask=token_mask[:, None],
            other=0.0,
        )
        wg = tl.load(
            wg_ptr
            + expert_id_i64 * stride_wg_ne
            + current_dh[:, None] * stride_wg_dh
            + de_offs[None, :] * stride_wg_de,
            mask=de_mask[None, :],
            other=0.0,
        )
        wu = tl.load(
            wu_ptr
            + expert_id_i64 * stride_wu_ne
            + current_dh[:, None] * stride_wu_dh
            + de_offs[None, :] * stride_wu_de,
            mask=de_mask[None, :],
            other=0.0,
        )
        gate_acc += tl.dot(x, wg)
        up_acc += tl.dot(x, wu)

    # Preserve vllm-omni native BF16 projection materialization.
    gate_acc = gate_acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    up_acc = up_acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.minimum(gate_acc, SWIGLU7_LIMIT)
    up = tl.maximum(tl.minimum(up_acc, SWIGLU7_LIMIT), -SWIGLU7_LIMIT)
    hidden = gate * tl.sigmoid(SWIGLU7_ALPHA * gate) * (up + SWIGLU7_BIAS)
    hidden_ptrs = (
        hidden_ptr
        + local_tile_id * stride_hidden_tile
        + t_offs[:, None] * stride_hidden_t
        + de_offs[None, :] * stride_hidden_de
    )
    tl.store(
        hidden_ptrs,
        hidden.to(hidden_ptr.dtype.element_ty),
        mask=token_mask[:, None] & de_mask[None, :],
    )


@triton.jit
def _mh_moe_stage2_kernel(
    hidden_ptr,
    wd_ptr,
    y_ptr,
    gather_ids_ptr,
    probs_ptr,
    route_counts_ptr,
    route_experts_ptr,
    route_positions_ptr,
    tile_expert_ids_ptr,
    tile_token_starts_ptr,
    tile_token_ends_ptr,
    tile_base,
    stride_hidden_tile,
    stride_hidden_t,
    stride_hidden_de,
    stride_wd_ne,
    stride_wd_de,
    stride_wd_dh,
    stride_y_s,
    stride_y_h,
    stride_y_dh,
    d_head: tl.constexpr,
    d_expert: tl.constexpr,
    num_heads: tl.constexpr,
    num_experts: tl.constexpr,
    block_t: tl.constexpr,
    block_dh: tl.constexpr,
    block_de: tl.constexpr,
    sequence: tl.constexpr,
    route_width: tl.constexpr,
):
    local_tile_id = tl.program_id(0)
    dh_block_id = tl.program_id(1)
    tile_id = tile_base + local_tile_id

    expert_id = tl.load(tile_expert_ids_ptr + tile_id)
    if expert_id < 0:
        return
    expert_id_i64 = expert_id.to(tl.int64)
    head_id = expert_id // (num_experts // num_heads)
    token_start = tl.load(tile_token_starts_ptr + tile_id)
    expert_end = tl.load(tile_token_ends_ptr + tile_id)

    t_offs = tl.arange(0, block_t)
    dh_offs = dh_block_id * block_dh + tl.arange(0, block_dh)
    de_offs = tl.arange(0, block_de)
    sorted_pos = token_start + t_offs
    token_mask = sorted_pos < expert_end
    dh_mask = dh_offs < d_head
    gather_ids = tl.load(gather_ids_ptr + sorted_pos, mask=token_mask, other=0).to(tl.int64)
    probs = tl.load(probs_ptr + sorted_pos, mask=token_mask, other=0.0)

    acc = tl.zeros((block_t, block_dh), dtype=tl.float32)
    for de_start in tl.range(0, d_expert, block_de):
        current_de = de_start + de_offs
        hidden = tl.load(
            hidden_ptr
            + local_tile_id * stride_hidden_tile
            + t_offs[:, None] * stride_hidden_t
            + current_de[None, :] * stride_hidden_de,
            mask=token_mask[:, None] & (current_de[None, :] < d_expert),
            other=0.0,
        )
        wd = tl.load(
            wd_ptr
            + expert_id_i64 * stride_wd_ne
            + current_de[:, None] * stride_wd_de
            + dh_offs[None, :] * stride_wd_dh,
            mask=(current_de[:, None] < d_expert) & dh_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(hidden, wd)

    # Preserve down and probability BF16 materialization before weighting.
    acc = acc.to(y_ptr.dtype.element_ty).to(tl.float32)
    probs = probs.to(y_ptr.dtype.element_ty).to(tl.float32)
    acc *= probs[:, None]
    # One program owns the complete head. Atomic slot reservation is integer;
    # the subsequent reduction sorts by expert id before BF16 additions.
    head_token = head_id.to(tl.int64) * sequence + gather_ids
    slot = tl.atomic_add(route_counts_ptr + head_token, 1, mask=token_mask)
    slot_ptr = head_token * route_width + slot
    tl.store(route_experts_ptr + slot_ptr, expert_id, mask=token_mask)
    tl.store(route_positions_ptr + slot_ptr, sorted_pos, mask=token_mask)
    tl.store(
        y_ptr + sorted_pos[:, None] * stride_y_s + dh_offs[None, :] * stride_y_dh,
        acc.to(y_ptr.dtype.element_ty),
        mask=token_mask[:, None] & dh_mask[None, :],
    )


@triton.jit
def _ordered_route_reduce(
    routed_ptr,
    route_experts_ptr,
    route_positions_ptr,
    output_ptr,
    stride_y_s,
    stride_y_h,
    stride_y_dh,
    sequence: tl.constexpr,
    d_head: tl.constexpr,
    top_k: tl.constexpr,
    route_width: tl.constexpr,
):
    head_token = tl.program_id(0)
    slots = tl.arange(0, route_width)
    experts = tl.load(route_experts_ptr + head_token * route_width + slots)
    positions = tl.load(route_positions_ptr + head_token * route_width + slots)
    dh = tl.arange(0, d_head)
    acc = tl.zeros((d_head,), dtype=tl.float32)
    for _ in tl.static_range(top_k):
        expert = tl.min(experts, 0)
        pos = tl.sum(tl.where(experts == expert, positions, 0), 0).to(tl.int64)
        value = tl.load(routed_ptr + pos * d_head + dh).to(tl.float32)
        # Match native per-expert index_add_, including each BF16 addition.
        acc = (acc + value).to(output_ptr.dtype.element_ty).to(tl.float32)
        experts = tl.where(experts == expert, 2147483647, experts)
    head = head_token // sequence
    token = head_token % sequence
    tl.store(output_ptr + token.to(tl.int64) * stride_y_s + head * stride_y_h + dh * stride_y_dh, acc)


def two_stage_mh_moe_forward(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Compute supported BF16 experts with at most 1 GiB of hidden scratch.

    Weighted routes are reduced in expert order with BF16 rounding after each
    addition, matching the native oracle. The backend falls back for deterministic mode,
    unsupported shapes/dtypes, and small inputs. Tile counts stay on device.
    """
    if gather_ids.numel() == 0:
        return torch.zeros_like(x)
    heads, dh = x.shape[1:]
    de = w_down.shape[1]
    experts = expert_offsets.numel() - 1
    if x.dtype != torch.bfloat16 or dh != 256 or de != 1280:
        raise ValueError("two-stage experts require BF16 head=256, intermediate=1280")
    block_t, block_de, block_dh = 64, 128, 64
    down_block_de, down_block_dh = 32, 256
    # Bound allocation independently of sequence length, head count or rank count.
    tokens = x.shape[0]
    top_k, remainder = divmod(gather_ids.numel(), tokens * heads)
    if remainder or not 1 <= top_k <= 8:
        raise ValueError("ordered experts require complete unique top-k routes, k<=8")
    route_bytes = gather_ids.numel() * dh * x.element_size()
    if route_bytes > MAX_ROUTE_OUTPUT_BYTES:
        raise ValueError("ordered route output exceeds 1 GiB budget")
    max_tiles = triton.cdiv(gather_ids.numel(), block_t) + experts
    chunk_tiles = min(max_tiles, _HIDDEN_SCRATCH_BUDGET_BYTES // (block_t * de * x.element_size()))
    counts = expert_offsets.diff()
    cumulative_tiles = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=x.device),
            ((counts + block_t - 1) // block_t).cumsum(0, dtype=torch.int32),
        )
    )
    hidden = torch.empty((chunk_tiles, block_t, de), device=x.device, dtype=x.dtype)
    output = torch.empty_like(x)
    routed_output = torch.empty((gather_ids.numel(), dh), device=x.device, dtype=x.dtype)
    route_counts = torch.zeros(tokens * heads, device=x.device, dtype=torch.int32)
    route_experts = torch.full((tokens * heads, 8), 2147483647, device=x.device, dtype=torch.int32)
    route_positions = torch.zeros_like(route_experts)
    tile_experts = torch.empty(max_tiles, device=x.device, dtype=torch.int32)
    starts = torch.empty_like(tile_experts)
    ends = torch.empty_like(tile_experts)
    _mh_moe_tile_metadata_kernel[(max_tiles,)](
        expert_offsets,
        cumulative_tiles,
        tile_experts,
        starts,
        ends,
        num_experts=experts,
        log2_num_experts=max(1, math.ceil(math.log2(experts + 1))),
        block_t=block_t,
        num_warps=1,
    )
    for tile_base in range(0, max_tiles, chunk_tiles):
        active = min(chunk_tiles, max_tiles - tile_base)
        _mh_moe_stage1_kernel[(active, triton.cdiv(de, block_de))](
            x,
            w_gate,
            w_up,
            hidden,
            gather_ids,
            tile_experts,
            starts,
            ends,
            tile_base,
            *x.stride(),
            *w_gate.stride(),
            *w_up.stride(),
            *hidden.stride(),
            d_head=dh,
            d_expert=de,
            num_heads=heads,
            num_experts=experts,
            block_t=block_t,
            block_de=block_de,
            block_dh=block_dh,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=16,
            kpack=1,
            waves_per_eu=1,
            enable_fp_fusion=False,
        )
        _mh_moe_stage2_kernel[(active, 1)](
            hidden,
            w_down,
            routed_output,
            gather_ids,
            probs,
            route_counts,
            route_experts,
            route_positions,
            tile_experts,
            starts,
            ends,
            tile_base,
            *hidden.stride(),
            *w_down.stride(),
            routed_output.stride(0),
            0,
            routed_output.stride(1),
            d_head=dh,
            d_expert=de,
            num_heads=heads,
            num_experts=experts,
            block_t=block_t,
            block_dh=down_block_dh,
            block_de=down_block_de,
            sequence=tokens,
            route_width=8,
            num_warps=4,
            num_stages=2,
            matrix_instr_nonkdim=16,
            kpack=1,
            waves_per_eu=1,
            enable_fp_fusion=False,
        )
    _ordered_route_reduce[(tokens * heads,)](
        routed_output,
        route_experts,
        route_positions,
        output,
        *output.stride(),
        sequence=tokens,
        d_head=dh,
        top_k=top_k,
        route_width=8,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
