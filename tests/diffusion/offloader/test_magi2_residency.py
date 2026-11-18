# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.magi2.pipeline_magi2 import Magi2Pipeline

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize("failure", [None, "load", "sample"])
def test_magi2_residency_spans_steps_and_releases_on_failure(failure):
    events = []

    def load():
        events.append("load")
        if failure == "load":
            raise RuntimeError("load failed")

    obj = SimpleNamespace(
        _dlo_residency_controller=SimpleNamespace(
            load_resident_layers=load, offload_resident_layers=lambda: events.append("offload")
        )
    )

    def sample():
        with Magi2Pipeline._resident_dit_layers_on_device(obj):
            for _ in range(3):
                events.append("step")
            if failure == "sample":
                raise RuntimeError("sample failed")

    if failure:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            sample()
    else:
        sample()
    assert events == (["load", "offload"] if failure == "load" else ["load", "step", "step", "step", "offload"])
    assert Magi2Pipeline._offload_plan.resident_dit_paths == frozenset({"transformer"})


def test_magi2_without_resident_controller():
    with Magi2Pipeline._resident_dit_layers_on_device(SimpleNamespace()):
        pass
