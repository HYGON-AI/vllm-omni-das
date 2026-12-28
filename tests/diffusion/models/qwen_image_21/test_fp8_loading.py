# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as transformer
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import QwenImage21Pipeline
from vllm_omni.diffusion.registry import _prepare_diffusion_quant_config
from vllm_omni.quantization.factory import build_quant_config
from vllm_omni.quantization.hygon_fp8 import QwenImage21HygonFp8Config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("component", [False, True])
def test_fp8_rejects_other_pipelines(component):
    spec = {"method": "fp8", "weight_scheme": "per_channel_hygon_qwen_image_21"}
    config = build_quant_config({"transformer": spec} if component else spec)
    od_config = SimpleNamespace(quantization_config=config, model_class_name="QwenImagePipeline")
    with pytest.raises(ValueError, match="only supported by QwenImage21Pipeline"):
        _prepare_diffusion_quant_config(od_config, torch.nn.Module)


def test_distill_adapter_rejected_before_component_loading():
    config = SimpleNamespace(quantization_config=QwenImage21HygonFp8Config(), lora_backend="distill", lora_path="lora")
    with pytest.raises(ValueError, match="Merge the adapter"):
        QwenImage21Pipeline(od_config=config)


@pytest.mark.parametrize("parts", [("q", "k"), ("k", "v", "q"), ("qkv",)])
def test_online_fp8_qkv_completeness(parts):
    prefix = "transformer_blocks.0.attn.to_"
    weight = torch.empty(3, 2, dtype=torch.float8_e4m3fn)
    scale = torch.empty(3, 1)

    def load(param, value, shard=None):
        if shard is None:
            param.copy_(value)
        else:
            param["qkv".index(shard)].copy_(value.squeeze(0))

    weight.weight_loader = scale.weight_loader = load
    params = {prefix + "qkv.weight": weight, prefix + "qkv.weight_scale": scale}
    model = SimpleNamespace(
        named_parameters=params.items, quant_config=QwenImage21HygonFp8Config(), _nz_weights_supported=False
    )
    weights = [(prefix + part + ".weight", torch.ones(len(part), 2)) for part in parts]
    load_weights = transformer.QwenImage21Transformer2DModel.load_weights
    if parts == ("q", "k"):
        with pytest.raises(ValueError, match=r"missing .*'v'.*to_qkv\.weight"):
            load_weights(model, weights)
    else:
        assert params.keys() <= load_weights(model, weights)
        torch.testing.assert_close(weight.float() * scale, torch.ones(3, 2))


@pytest.mark.parametrize("scale_first", [True, False])
def test_online_fp8_rejects_checkpoint_scale(scale_first):
    prefix = "transformer_blocks.0.img_mlp.proj"
    weight = torch.empty(1, 2, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(1, 1)
    scale.weight_loader = torch.Tensor.copy_
    params = {f"{prefix}.weight": weight, f"{prefix}.weight_scale": scale}
    model = SimpleNamespace(
        named_parameters=params.items, quant_config=QwenImage21HygonFp8Config(), _nz_weights_supported=False
    )
    entries = [(f"{prefix}.weight", torch.full((1, 2), 14.0)), (f"{prefix}.weight_scale", torch.full((1, 1), 99.0))]
    with pytest.raises(ValueError, match="checkpoint scale .*proj.weight_scale is unsupported"):
        transformer.QwenImage21Transformer2DModel.load_weights(model, reversed(entries) if scale_first else entries)
    assert scale.item() == (0.0 if scale_first else 1.0)
