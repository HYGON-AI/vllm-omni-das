# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm routed experts using the shared Triton gather/GEMM/scatter kernel."""

import os

import torch

from ..cuda.fused_moe_kernels import global_sort_routes, triton_mh_moe_forward
from ..native.mh_moe import Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE
from ..native.mh_moe import torch_mh_moe_forward
from .two_stage_moe import MAX_ROUTE_OUTPUT_BYTES, two_stage_mh_moe_forward


class Magi2MultiHeadMoE(NativeMagi2MultiHeadMoE):
    """Keep native routing and weight storage, fuse supported BF16 experts."""

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        probabilities, indices = self._route(x_heads)
        gather_ids, sorted_probs, offsets = global_sort_routes(probabilities, indices, self.num_experts)
        if (
            x_heads.is_cuda
            and x_heads.dtype == torch.bfloat16
            and self.d_head % 64 == 0
            and self.d_expert % 32 == 0
            and not torch.compiler.is_compiling()
        ):
            deterministic = os.environ.get("MAGI2_DETERMINISTIC", "0") == "1"
            if (
                os.environ.get("MAGI2_ROCM_TWO_STAGE_MOE", "0") == "1"
                and not deterministic
                and x_heads.shape[0] >= 8192
                and self.d_head == 256
                and self.d_expert == 1280
                and self.top_k <= 8
                and gather_ids.numel() == x_heads.shape[0] * x_heads.shape[1] * self.top_k
                and gather_ids.numel() * self.d_head * x_heads.element_size() <= MAX_ROUTE_OUTPUT_BYTES
            ):
                return two_stage_mh_moe_forward(
                    x_heads,
                    gather_ids,
                    sorted_probs,
                    offsets,
                    self.W_gate,
                    self.W_up,
                    self.W_down,
                )
            return triton_mh_moe_forward(
                x_heads,
                gather_ids,
                sorted_probs,
                offsets,
                self.W_gate,
                self.W_up,
                self.W_down,
                deterministic=deterministic,
                preserve_eager_rounding=True,
            )
        return torch_mh_moe_forward(
            x_heads,
            gather_ids,
            sorted_probs,
            offsets,
            self.W_gate,
            self.W_up,
            self.W_down,
        )
