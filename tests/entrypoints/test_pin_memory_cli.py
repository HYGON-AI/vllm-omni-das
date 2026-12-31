# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig, extract_diffusion_stage_config_kwargs
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload
from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize("flag,expected", [(None, True), ("--pin-cpu-memory", True), ("--no-pin-cpu-memory", False)])
@pytest.mark.parametrize("resident", [0, 40])
def test_cli_pin_policy_keeps_rank_local_dlo(flag, expected, resident):
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="subcommand"))
    argv = [
        "serve",
        "fake-model",
        "--omni",
        "--enable-distributed-layerwise-offload",
        "--dlo-no-use-allgather",
        "--dlo-resident-layers",
        str(resident),
    ]
    if flag:
        argv.append(flag)
    args = parser.parse_args(argv)
    explicit = args.get_explicit_kwargs_dict()
    if flag:
        assert explicit["pin_cpu_memory"] is expected
    else:
        assert "pin_cpu_memory" not in explicit
    for name in ("subcommand", "model_tag", "omni"):
        explicit.pop(name, None)
    explicit["model_class_name"] = "Magi2Pipeline"
    stages = StageConfigFactory.create_typed_default_diffusion("fake-model", explicit)
    engine_args = build_engine_args_dict_from_omni_stage_config(stages.stage_configs[0], "fake-model")
    payload = extract_diffusion_stage_config_kwargs(engine_args, stage_id=0, include_engine_adapter_metadata=True)
    config = OmniDiffusionConfig.from_kwargs(**payload)
    resolved = resolve_offload(config)
    assert config.pin_cpu_memory is expected and resolved.pin_memory is expected
    assert resolved.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
    assert not resolved.any_allgather and resolved.resident_layers == resident


@pytest.mark.parametrize("override", [False, True])
def test_registered_diffusion_pin_policy(override):
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="subcommand"))
    argv = ["serve", "fake-model", "--omni", "--no-pin-cpu-memory"]
    if override:
        argv.extend(["--diffusion-offload-config", '{"mode":"layer","components":["dit"],"pin_memory":true}'])
    explicit = parser.parse_args(argv).get_explicit_kwargs_dict()
    for name in ("subcommand", "model_tag", "omni"):
        explicit.pop(name, None)
    stages = VllmOmniConfig.from_pipeline_config(OMNI_PIPELINES["wan2_2_ti2v"], cli_overrides=explicit)
    engine_args = build_engine_args_dict_from_omni_stage_config(stages.stage_configs[0], "fake-model")
    payload = extract_diffusion_stage_config_kwargs(engine_args, stage_id=0, include_engine_adapter_metadata=True)
    config = OmniDiffusionConfig.from_kwargs(**payload)
    assert config.pin_cpu_memory is override
    assert resolve_offload(config).pin_memory is override


def test_public_offload_pin_setting_still_takes_precedence():
    config = OmniDiffusionConfig(
        model="fake-model",
        model_class_name="Magi2Pipeline",
        pin_cpu_memory=True,
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "pin_memory": False,
            "layer_options": {"dit": {"weight_transfer": "rank-local", "resident_layers": 40}},
        },
    )
    assert not config.pin_cpu_memory
    assert not resolve_offload(config).pin_memory
