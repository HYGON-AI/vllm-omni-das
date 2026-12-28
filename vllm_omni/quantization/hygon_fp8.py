# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reduced-range Qwen-Image 2.1 FP8 using the LightX2V Hygon arithmetic."""

import re

import torch
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.parameter import ChannelQuantScaleParameter, ModelWeightParameter
from vllm.triton_utils import HAS_TRITON, tl, triton

_QUANTIZED_WEIGHTS = (
    r"(?:.*\.)?transformer_blocks\.\d+\."
    r"(?:attn\.(?:to_qkv|to_out\.0)|img_mlp\.(?:proj|gate_layer|out))\.weight"
)
_WEIGHT_QMAX = 14.0


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize complete output channels before the tensor-parallel loader shards them."""
    values = weight.to(dtype=torch.float32, copy=True)
    scales = values.abs().amax(dim=1, keepdim=True).clamp_min_(1e-8).div_(_WEIGHT_QMAX)
    quantized = values.div_(scales).clamp_(-_WEIGHT_QMAX, _WEIGHT_QMAX).to(torch.float8_e4m3fn)
    return quantized, scales


if HAS_TRITON:

    @triton.jit
    def _quantize_tokens(x, quantized, scales, width: tl.constexpr, block: tl.constexpr, modulation=None):
        row = tl.program_id(0)
        col = tl.arange(0, block)
        offset = row * width + col
        values = tl.load(x + offset, col < width, other=0).to(tl.float32)
        if modulation is not None:
            factors = tl.load(modulation + offset, col < width, other=0).to(tl.float32)
            # Preserve the eager modulation's rounding before finding the FP8 scale.
            values = (values * factors).to(x.dtype.element_ty).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1e-8) * (1.0 / 7.0)
        fp8 = tl.clamp(tl.div_rn(values, scale), -7.0, 7.0)
        tl.store(quantized + offset, fp8, col < width)
        tl.store(scales + row, scale)


def quantize_activation(
    x: torch.Tensor, *, use_triton: bool, modulation: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if modulation is not None and (
        not HAS_TRITON
        or not use_triton
        or modulation.shape != x.shape
        or modulation.dtype != x.dtype
        or modulation.device != x.device
        or not modulation.is_contiguous()
    ):
        x = x * modulation
        modulation = None
    if HAS_TRITON and use_triton and x.numel():
        x = x.contiguous()
        quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scales = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        _quantize_tokens[(x.shape[0],)](
            x,
            quantized,
            scales,
            x.shape[1],
            triton.next_power_of_2(x.shape[1]),
            modulation=modulation,
            num_warps=8,
        )
        return quantized, scales

    values = x.float()
    scales = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    return (values / scales).clamp(-7.0, 7.0).to(torch.float8_e4m3fn), scales


class QwenImage21HygonFp8Config(QuantizationConfig):
    """Use reduced-range E4M3 weights for the Qwen-Image DiT.

    Selected with ``method: fp8`` plus ``weight_scheme: per_channel_hygon_qwen_image_21``.
    Weights are quantized in ``load_weights`` from the base checkpoint, one
    FP32 scale per output channel, before tensor-parallel sharding. Passing
    any other key is an error: pre-quantized DiT checkpoints exported by other
    runtimes are not accepted.
    """

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def from_config(cls, config):
        unsupported = sorted(set(config) - {"method", "weight_scheme"})
        if unsupported:
            raise ValueError(
                "fp8 with weight_scheme=per_channel_hygon_qwen_image_21 quantizes the base DiT checkpoint at "
                f"load time and accepts no other settings, got {unsupported}"
            )
        return cls()

    def get_name(self) -> str:
        return "fp8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, LinearBase):
            return None
        if re.fullmatch(_QUANTIZED_WEIGHTS, prefix + ".weight") is None:
            return UnquantizedLinearMethod()
        return HygonFp8LinearMethod()


@register_weight_loader_v2_supported_method
class HygonFp8LinearMethod(LinearMethodBase):
    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        output_channels = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty((output_channels, input_size_per_partition), dtype=torch.float8_e4m3fn),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )
        layer.register_parameter(
            "weight_scale",
            ChannelQuantScaleParameter(
                data=torch.empty((output_channels, 1), dtype=torch.float32),
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )

    def process_weights_after_loading(self, layer):
        device = layer.weight.device
        if torch.version.hip is None or device.type != "cuda":
            raise RuntimeError("Qwen-Image 2.1 Hygon FP8 requires a HIP device")
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        if arch != "gfx938":
            raise RuntimeError(f"Qwen-Image 2.1 Hygon FP8 requires gfx938, got {arch}")
        layer._hygon_fp8_triton = True

    def quantize_input(self, layer, x, modulation=None):
        rows = x.reshape(-1, x.shape[-1])
        modulation_rows = None if modulation is None else modulation.expand_as(x).reshape_as(rows)
        return quantize_activation(rows, use_triton=layer._hygon_fp8_triton, modulation=modulation_rows)

    def apply(self, layer, x, bias=None):
        return self.apply_quantized(layer, x, self.quantize_input(layer, x), bias)

    def apply_quantized(self, layer, x, activation, bias=None):
        shape = (*x.shape[:-1], layer.weight.shape[0])
        quantized, scales = activation
        if not quantized.shape[0]:
            return x.new_empty(shape)
        out = torch._scaled_mm(
            quantized,
            layer.weight.t(),
            scale_a=scales,
            scale_b=layer.weight_scale.view(1, -1),
            bias=None if bias is None else bias.to(x.dtype).contiguous(),
            out_dtype=x.dtype,
            use_fast_accum=False,
        )
        return out.view(shape)
