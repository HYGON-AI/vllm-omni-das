# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.diffusion.offloader.distributed_layerwise_backend as backend
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import (
    DistributedLayerwiseOffloadBackend as Backend,
)
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import (
    DistributedLayerwiseOffloadHook as Hook,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def hook_for(source):
    n = 0 if not source.numel() else 1 + sum((n - 1) * s for n, s in zip(source.shape, source.stride()))
    m = {"name": "weight", "numel": n, "offset": 0, "shape": source.shape, "stride": source.stride()}
    return SimpleNamespace(
        rank_local_mmap=True,
        registered_mmap=False,
        cpu_shards={},
        metadata={source.dtype: [m]},
        cpu_sources={source.dtype: [{"name": "weight", "tensor": source, "transform": None}]},
        _pack_mmap_sources=Hook._pack_mmap_sources,
    )


@pytest.fixture
def host_allocator(monkeypatch):
    empty = torch.empty
    calls = []

    def allocate(n, **kw):
        calls.append((n, kw.copy()))
        kw.pop("pin_memory", None)
        return empty(n, **kw)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(backend, "_dtype_size", lambda dtype: 4 if dtype == torch.float32 else 2)
    return calls


@pytest.mark.parametrize("value", ["-1", "bad", "1.5", ""])
def test_prepack_invalid_budget(monkeypatch, value):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", value)
    with pytest.raises(ValueError, match="non-negative integer"):
        Backend._prepack_rank_local_sources([])


def test_prepack_disabled_keeps_original_path(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", raising=False)
    h = hook_for(torch.arange(12.0))
    Backend._prepack_rank_local_sources([h])
    assert h.rank_local_mmap and h.cpu_shards == {}


def test_prepack_skips_oversized_layer_before_allocation(monkeypatch, host_allocator):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    h = hook_for(torch.arange(1.0))
    h.metadata[torch.float32][0]["numel"] = 2**29
    Backend._prepack_rank_local_sources([h])
    assert host_allocator == [] and h.rank_local_mmap


def test_prepack_partial_budget_keeps_later_layers_on_staging(monkeypatch, host_allocator):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    # Scale the accounting, not the allocations, to exercise an exact GiB cap.
    monkeypatch.setattr(backend, "_dtype_size", lambda dtype: 2**28)
    hooks = [hook_for(torch.arange(float(n))) for n in (3, 2, 1)]
    Backend._prepack_rank_local_sources(hooks)
    assert [h.rank_local_mmap for h in hooks] == [False, True, False]
    assert hooks[1].cpu_shards == {}
    assert sum(n for n, _ in host_allocator) * 2**28 == 1024**3
    for h, n in zip(hooks, (3, 2, 1)):
        if not h.rank_local_mmap:
            torch.testing.assert_close(h.cpu_shards[torch.float32], torch.arange(float(n)), rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["contiguous", "transpose_offset", "holes"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepack_preserves_values_and_strides(monkeypatch, host_allocator, layout, dtype):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    base = torch.arange(100, dtype=dtype)
    src = base[7:67].reshape(3, 20)
    if layout == "transpose_offset":
        src = src.t()
    if layout == "holes":
        src = src[:, ::2].t()
    h = hook_for(src)
    Backend._prepack_rank_local_sources([h])
    assert not h.rank_local_mmap
    result = torch.as_strided(h.cpu_shards[dtype], src.shape, src.stride())
    torch.testing.assert_close(result, src, atol=0, rtol=0)
    assert result.stride() == src.stride() and all(kw["pin_memory"] for _, kw in host_allocator)
    # Later source changes cannot change the retained immutable packed copy.
    before = result.clone()
    base.add_(10)
    torch.testing.assert_close(result, before, atol=0, rtol=0)


def test_prepack_allocation_failure_commits_no_hooks(monkeypatch, host_allocator):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    hooks = [hook_for(torch.arange(12.0)), hook_for(torch.arange(7.0))]
    allocate = torch.empty

    def fail_second(n, **kw):
        if n == 7:
            raise RuntimeError("pin allocation failed")
        return allocate(n, **kw)

    monkeypatch.setattr(torch, "empty", fail_second)
    with pytest.raises(RuntimeError, match="pin allocation failed"):
        Backend._prepack_rank_local_sources(hooks)
    assert all(h.rank_local_mmap and h.cpu_shards == {} for h in hooks)


def test_prepack_skips_registered_direct_sources(monkeypatch, host_allocator):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    h = hook_for(torch.arange(3.0))
    h.registered_mmap = True
    Backend._prepack_rank_local_sources([h])
    assert h.rank_local_mmap and host_allocator == []


def test_prepack_unpinned_result_rejected(monkeypatch, host_allocator):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: False)
    h = hook_for(torch.arange(3.0))
    with pytest.raises(RuntimeError, match="requires pinned"):
        Backend._prepack_rank_local_sources([h])
    assert h.rank_local_mmap and h.cpu_shards == {}


def test_cached_prefetch_reuses_weights_without_cpu_staging(monkeypatch, host_allocator):
    from tests.diffusion.offloader.helpers import patch_offload_runtime

    patch_offload_runtime(monkeypatch, backend.current_omni_platform, synchronize=True)
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    current = torch.nn.Linear(2, 2, bias=False)
    following = torch.nn.Linear(2, 2, bias=False)
    expected = following.weight.detach().clone()
    hook = Hook(following, torch.device("cpu"), None, 1, 0, pin_memory=False, rank_local_mmap=True)
    hook.initialize_hook(current)
    Backend._prepack_rank_local_sources([hook])
    hook.gpu_buffers = [{torch.float32: torch.empty(4)} for _ in range(2)]

    def unexpected_stage(slot):
        pytest.fail("cached prefetch must not repack the CPU staging slot")

    monkeypatch.setattr(hook, "_stage_mmap_sources", unexpected_stage)
    for slot in [0, 1, 0, 1]:
        hook.prefetch_layer(slot)
        torch.testing.assert_close(hook.gpu_buffers[slot][torch.float32].reshape(2, 2), expected, rtol=0, atol=0)


@pytest.mark.parametrize("pin", ["0", "1"])
def test_all_resident_mmap_uses_bounded_staging_override(monkeypatch, tmp_path, host_allocator, pin):
    from safetensors.torch import save_file

    from tests.diffusion.offloader.helpers import patch_offload_runtime
    from vllm_omni.diffusion.model_loader.host_weight_plan import build_checkpoint_mmap_plan
    from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
    from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan

    patch_offload_runtime(monkeypatch, backend.current_omni_platform, synchronize=True)
    monkeypatch.setenv("VLLM_OMNI_DLO_PIN_STAGING_MEMORY", pin)

    class Transformer(torch.nn.Module):
        _layerwise_offload_blocks_attrs = ["blocks"]

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(2)])

    class Pipeline(torch.nn.Module):
        _offload_plan = OffloadPlan(resident_dit_paths=frozenset({"transformer"}))

        def __init__(self):
            super().__init__()
            self.transformer = Transformer()

        @staticmethod
        def _remap_ckpt_key(key):
            return key

    pipeline = Pipeline()
    weights = {name: torch.full_like(p, index + 1) for index, (name, p) in enumerate(pipeline.named_parameters())}
    save_file(weights, str(tmp_path / "model.safetensors"))
    result = build_checkpoint_mmap_plan(
        pipeline,
        dit_modules=(("transformer", pipeline.transformer),),
        sources=(),
        model_path=str(tmp_path),
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
    )
    assert result.plan is not None
    offloader = Backend(
        OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=False,
            dp_size=1,
            dlo_use_allgather=False,
            dlo_resident_layers=2,
        ),
        torch.device("cpu"),
        host_weight_plan=result.plan,
    )
    offloader.enable(pipeline)
    try:
        assert offloader.enabled and not offloader._all_hook_groups
        assert len(offloader._resident_layer_group._cpu_staging_buffers) == 2
        assert [kw["pin_memory"] for _, kw in host_allocator if "pin_memory" in kw] == [pin == "1"] * 2
        for _ in range(2):
            offloader.load_resident_layers()
            for name, p in pipeline.named_parameters():
                torch.testing.assert_close(p, weights[name], rtol=0, atol=0)
            offloader.offload_resident_layers()
    finally:
        offloader.disable()


@pytest.mark.parametrize("budget", ["0", "1"])
def test_resident_prepack_load_reuse(monkeypatch, host_allocator, budget):
    from tests.diffusion.offloader.helpers import patch_offload_runtime

    patch_offload_runtime(monkeypatch, backend.current_omni_platform, synchronize=True)
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", budget)
    block = torch.nn.Linear(2, 2, bias=False)
    expected = block.weight.detach().clone()
    group = backend.PinnedResidentLayerGroup(
        [block], torch.device("cpu"), backend.current_omni_platform.Stream(), False, rank_local_mmap=True
    )
    Backend._prepack_rank_local_sources([], group)
    assert bool(group._states[0]["cpu_shards"]) == (budget == "1")
    if budget == "1":

        def unexpected_pack(*args, **kwargs):
            pytest.fail("cached resident load must not pack mmap sources")

        monkeypatch.setattr(Hook, "_pack_mmap_sources", unexpected_pack)
    for _ in range(3):
        group.load()
        torch.testing.assert_close(block.weight, expected, rtol=0, atol=0)
        group.offload()


def test_resident_prepack_shares_budget_after_streaming(monkeypatch, host_allocator):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    monkeypatch.setattr(backend, "_dtype_size", lambda dtype: 2**28)
    hook = hook_for(torch.arange(3.0))
    residents = [hook_for(torch.arange(float(n))) for n in (2, 1)]
    states = [dict(metadata=h.metadata, cpu_sources=h.cpu_sources, cpu_shards={}) for h in residents]
    group = SimpleNamespace(rank_local_mmap=True, registered_mmap=False, _states=states)
    Backend._prepack_rank_local_sources([hook], group)
    assert not hook.rank_local_mmap
    assert [bool(s["cpu_shards"]) for s in states] == [False, True]
    assert sum(n for n, _ in host_allocator) * 2**28 == 1024**3


def test_resident_prepack_failure_commits_neither_path(monkeypatch, host_allocator):
    monkeypatch.setenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "1")
    hook = hook_for(torch.arange(3.0))
    resident = hook_for(torch.arange(7.0))
    state = dict(metadata=resident.metadata, cpu_sources=resident.cpu_sources, cpu_shards={})
    group = SimpleNamespace(rank_local_mmap=True, registered_mmap=False, _states=[state])
    allocate = torch.empty

    def fail(n, **kw):
        if n == 7:
            raise RuntimeError("resident allocation failed")
        return allocate(n, **kw)

    monkeypatch.setattr(torch, "empty", fail)
    with pytest.raises(RuntimeError, match="resident allocation failed"):
        Backend._prepack_rank_local_sources([hook], group)
    assert hook.rank_local_mmap and not hook.cpu_shards and not state["cpu_shards"]
