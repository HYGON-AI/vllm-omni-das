# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request-scoped EP split reuse without per-layer size collectives."""

from unittest.mock import Mock

import pytest
import torch

import vllm_omni.diffusion.models.magi2.layers.native.mh_moe as moe
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def make_layer():
    layer = moe.Magi2MultiHeadMoE(
        moe.Magi2MultiHeadMoEConfig(4, 2, 2, 1, 4, torch.float32),
        ep_group=Magi2ParallelGroup(None, 2, 0),
    )
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(-0.1, 0.1)
    return layer


def test_known_uneven_splits_match_discovery_without_size_collective(monkeypatch):
    layer = make_layer()
    x = torch.randn(2, 4)
    seen = []

    def dispatch(value, group, split_sizes):
        seen.append(list(split_sizes))
        return value[:, :1, :].contiguous()

    def discover(outputs, local, group):
        outputs[0].fill_(2)
        outputs[1].fill_(3)

    gather = Mock(side_effect=discover)
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(moe, "ep_dispatch", dispatch)
    monkeypatch.setattr(moe, "ep_undispatch", lambda value, group, split_sizes: value.repeat(1, 2, 1))
    with torch.no_grad():
        reference = layer(x)
        gather.assert_called_once()
        gather.reset_mock()
        gather.side_effect = AssertionError("known splits must avoid discovery")
        actual = layer(x, sequence_split_sizes=[2, 3])
    gather.assert_not_called()
    assert seen == [[2, 3], [2, 3]]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("split_sizes", [[2], [3, 2]])
def test_known_splits_still_validate_local_partition(monkeypatch, split_sizes):
    layer = make_layer()
    gather = Mock(side_effect=AssertionError("known splits must avoid discovery"))
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with pytest.raises(ValueError, match="EP sequence split sizes"):
        layer(torch.randn(2, 4), sequence_split_sizes=split_sizes)
    gather.assert_not_called()
