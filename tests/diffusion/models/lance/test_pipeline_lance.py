# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import pytest
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from vllm_omni.diffusion.models.lance.pipeline_lance import LancePipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_lance_load_weights_uses_canonical_name_for_shared_embedding():
    pipeline = object.__new__(LancePipeline)
    torch.nn.Module.__init__(pipeline)

    language_model = torch.nn.Module()
    language_model.model = torch.nn.Module()
    language_model.model.embed_tokens = VocabParallelEmbedding(4, 2, padding_size=1, disable_tp=True)
    pipeline.language_model = language_model
    pipeline.transformer = language_model.model
    pipeline.bagel = torch.nn.Module()
    pipeline.bagel.language_model = language_model
    pipeline.bagel.time_embedder = torch.nn.Linear(2, 2, bias=False)

    embedding_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    time_weight = torch.full((2, 2), 7.0)
    loaded = pipeline.load_weights(
        iter(
            [
                ("bagel.language_model.model.embed_tokens.weight", embedding_weight),
                ("bagel.time_embedder.weight", time_weight),
            ]
        )
    )

    assert loaded == {
        "language_model.model.embed_tokens.weight",
        "bagel.time_embedder.weight",
    }
    torch.testing.assert_close(language_model.model.embed_tokens.weight, embedding_weight)
    torch.testing.assert_close(pipeline.bagel.time_embedder.weight, time_weight)
