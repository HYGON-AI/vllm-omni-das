# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Real HCU sampling regressions using the HIP extension and production forward.

Tests use a weights-free synthetic trunk and are skipped when torch or a HIP
device is unavailable. No CPU-only mock dispatch tests are included.
Run explicitly with --noconftest when model/serving dependencies are unavailable.
These tests do not cover checkpoint loading, serving, torch.compile or graph capture.
OMNI_CODE_PREDICTOR_SOURCE optionally selects an unmodified pre-fix source snapshot.
"""

import ast
import dataclasses
import importlib.util
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

nn = torch.nn if torch is not None else None
pytestmark = pytest.mark.core_model

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(params=["float32", "float16", "bfloat16"])
def dtype(request):
    return getattr(torch, request.param)


@pytest.fixture(scope="module")
def sampler():
    source = ROOT / "vllm_omni/model_executor/models/qwen3_tts/hip_topk_sampler.py"
    spec = importlib.util.spec_from_file_location("_hcu_sampler_loader", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_hip_topk_sampler()


@pytest.fixture(scope="module")
def wrapper_types():
    source = Path(
        os.getenv(
            "OMNI_CODE_PREDICTOR_SOURCE",
            str(ROOT / "vllm_omni/model_executor/models/common/qwen3_code_predictor.py"),
        )
    )
    tree = ast.parse(source.read_text())
    config = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "CodePredictorWrapperConfig"
    )
    wrapper = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "CodePredictorWrapper")
    methods = {"_normalize_generators", "_sample_codes_gumbel", "forward"}
    wrapper.body = [node for node in wrapper.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    assert len(wrapper.body) == len(methods)
    namespace = {
        "__name__": __name__,
        "torch": torch,
        "nn": nn,
        "F": torch.nn.functional,
        "dataclasses": dataclasses,
        "Sequence": Sequence,
        "_UNIFORM_EPS": 1e-20,
    }
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    extracted = ast.fix_missing_locations(ast.Module(body=[future, config, wrapper], type_ignores=[]))
    exec(compile(extracted, str(source), "exec"), namespace)
    return namespace


class SamplerProbe:
    def __init__(self, extension):
        self.extension = extension
        self.calls = 0

    def topk_sample(self, values, indices, seed, offset):
        result = self.extension.topk_sample(values, indices, seed, offset)
        assert (result == indices).any(dim=1).all().item()
        self.calls += 1
        return result


@pytest.fixture
def make_wrapper(wrapper_types, sampler, monkeypatch):
    def make(dtype):
        wrapper = wrapper_types["CodePredictorWrapper"]()
        wrapper._num_groups = 4
        wrapper._wrapper_config = wrapper_types["CodePredictorWrapperConfig"](sampling_mode="per_call")
        wrapper._model_dtype = dtype
        wrapper._setup_compile = lambda: None
        wrapper._padded_bsz = lambda batch_size: batch_size
        wrapper._ensure_buffers = lambda device, precision, batch_size: None
        wrapper._proj_buf = torch.zeros((4, 5, 16), device="cuda", dtype=dtype)
        wrapper.small_to_mtp_projection = nn.Identity()
        wrapper._compiled_model_fwd = lambda values, positions: values.cumsum(dim=1)
        wrapper._bucket_pos_ids = {}
        wrapper._device_graphs = {}
        wrapper._prefix_graphs_enabled = False
        heads = []
        embeddings = []
        with torch.no_grad():
            positions = torch.arange(2048 * 16, device="cuda", dtype=torch.float32).reshape(2048, 16)
            for step in range(3):
                head = nn.Linear(16, 2048, bias=False, device="cuda", dtype=dtype)
                head.weight.copy_(torch.sin(positions * (0.013 + step * 0.003)) * 0.2)
                embedding = nn.Embedding(2048, 16, device="cuda", dtype=dtype)
                embedding.weight.copy_(torch.cos(positions * (0.017 + step * 0.005)) * 0.2)
                heads.append(head)
                embeddings.append(embedding)
        wrapper._lm_heads_list = nn.ModuleList(heads)
        wrapper._codec_embeds_list = nn.ModuleList(embeddings)
        probe = SamplerProbe(sampler)
        monkeypatch.setitem(wrapper_types, "get_hip_topk_sampler", object())
        monkeypatch.setitem(wrapper_types, "_get_hip_topk_sampler", lambda: probe)
        return SimpleNamespace(model=wrapper, probe=probe, namespace=wrapper_types)

    return make


def run_requests(model, request_ids, top_k, **kwargs):
    request_ids = torch.tensor(request_ids, device="cuda", dtype=torch.long)
    positions = torch.arange(16, device="cuda", dtype=torch.float32)
    hidden = torch.sin(request_ids[:, None].float() + positions * 0.07)
    embed = torch.cos(request_ids[:, None].float() + positions * 0.11)
    result = model(request_ids, embed, hidden, top_k=top_k, **kwargs)
    assert result.shape == (len(request_ids), 4)
    assert result.dtype == torch.long
    assert ((result >= 0) & (result < 2048)).all().item()
    assert torch.equal(result[:, 0], request_ids)
    return result


def row_generators(request_ids):
    return [torch.Generator(device="cuda").manual_seed(1000 + request_id) for request_id in request_ids]


@pytest.mark.rocm
@pytest.mark.skipif(
    torch is None or not torch.version.hip or not torch.cuda.is_available(),
    reason="Requires torch and a real HIP device",
)
class TestHIPSampling:
    @pytest.mark.parametrize("batch_size", [1, 4])
    @pytest.mark.parametrize("top_k", [1, 1024])
    def test_real_kernel_bounds_and_repeatability(self, sampler, dtype, batch_size, top_k):
        logits = torch.sin(torch.arange(batch_size * 2048, device="cuda").float()).reshape(batch_size, 2048).to(dtype)
        values, indices = logits.topk(top_k, dim=-1)
        result = sampler.topk_sample(values.contiguous(), indices.contiguous(), 1234, 64)
        repeated = sampler.topk_sample(values.contiguous(), indices.contiguous(), 1234, 64)
        assert result.shape == (batch_size, 1)
        assert result.dtype == indices.dtype
        assert result.is_cuda
        assert (result == indices).any(dim=1).all().item()
        assert torch.equal(result, repeated)
        if top_k == 1:
            assert torch.equal(logits.gather(1, result), logits.max(dim=-1, keepdim=True).values)

    def test_real_kernel_rejects_unsupported_k(self, sampler, dtype):
        values = torch.zeros((2, 1025), device="cuda", dtype=dtype)
        indices = torch.arange(1025, device="cuda").expand(2, -1).contiguous()
        with pytest.raises(RuntimeError, match=r"top_k must be in \[1, 1024\]"):
            sampler.topk_sample(values, indices, 1234, 0)

    def test_real_kernel_distribution(self, sampler):
        logits = torch.tensor([1.5, 0.5, 0.0, -1.0], device="cuda")
        values = logits.expand(8192, -1).contiguous()
        indices = torch.arange(4, device="cuda").expand(8192, -1).contiguous()
        output = sampler.topk_sample(values, indices, 1234, 0)
        frequencies = torch.bincount(output.flatten(), minlength=4).float() / output.numel()
        torch.testing.assert_close(frequencies, logits.softmax(dim=0), atol=0.025, rtol=0)

    @pytest.mark.parametrize("top_k", [1, 1024, 1025])
    def test_forward_without_generator_uses_bounded_hip(self, make_wrapper, dtype, top_k):
        harness = make_wrapper(dtype)
        run_requests(harness.model, [1, 2, 3], top_k)
        assert harness.probe.calls == (3 if top_k <= 1024 else 0)
        assert getattr(harness.model, "_hip_sampler_offset", 0) == (288 if top_k <= 1024 else 0)

    @pytest.mark.parametrize("top_k", [1, 1024, 1025])
    def test_forward_honors_batch_generator_with_extension_on_and_off(self, make_wrapper, dtype, top_k):
        harness = make_wrapper(dtype)
        generator = torch.Generator(device="cuda").manual_seed(31415)
        initial = generator.get_state().clone()
        enabled = run_requests(harness.model, [1, 2, 3], top_k, generator=generator)
        final = generator.get_state().clone()
        assert harness.probe.calls == 0
        assert not torch.equal(initial, final)
        harness.namespace["get_hip_topk_sampler"] = None
        generator.set_state(initial)
        disabled = run_requests(harness.model, [1, 2, 3], top_k, generator=generator)
        assert torch.equal(enabled, disabled)
        assert torch.equal(final, generator.get_state())

    @pytest.mark.parametrize("top_k", [1, 1024, 1025])
    def test_forward_per_row_seed_solo_batch_reorder_retry(self, make_wrapper, dtype, top_k):
        harness = make_wrapper(dtype)
        expected = {}
        expected_states = {}
        for request_id in [1, 2, 3]:
            generators = row_generators([request_id])
            expected[request_id] = run_requests(harness.model, [request_id], top_k, generators=generators)[0]
            expected_states[request_id] = generators[0].get_state().clone()
        for extension_enabled in [True, False]:
            harness.namespace["get_hip_topk_sampler"] = object() if extension_enabled else None
            for request_ids in [[1, 2, 3], [3, 1, 2], [1, 2, 3]]:
                torch.rand(37, device="cuda")
                generators = row_generators(request_ids)
                actual = run_requests(harness.model, request_ids, top_k, generators=generators)
                for row, request_id in enumerate(request_ids):
                    assert torch.equal(actual[row], expected[request_id])
                    assert torch.equal(generators[row].get_state(), expected_states[request_id])
        assert harness.probe.calls == 0

    @pytest.mark.parametrize("top_k", [1, 1024, 1025])
    def test_seeded_forward_never_loads_extension(self, make_wrapper, top_k):
        harness = make_wrapper(torch.float32)

        def fail_load():
            pytest.fail("Seeded requests must not load the optional HIP extension")

        harness.namespace["_get_hip_topk_sampler"] = fail_load
        run_requests(harness.model, [1, 2, 3], top_k, generators=row_generators([1, 2, 3]))
