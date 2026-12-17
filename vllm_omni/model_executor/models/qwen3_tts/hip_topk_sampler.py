# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from torch.utils.cpp_extension import load

_EXTENSION_NAME = "qwen3_tts_topk_sample_ext"


@lru_cache(maxsize=1)
def get_hip_topk_sampler() -> ModuleType:
    """Build and load the optional Qwen3-TTS HIP top-k sampler extension.

    This extension keeps PyTorch top-k in the caller and only replaces the
    top-k softmax/multinomial section. It is loaded lazily so default serving
    does not pay compile or import overhead.
    """

    source_dir = Path(__file__).resolve().parent
    sources = [
        source_dir / "hip_topk_sample.cpp",
        source_dir / "hip_topk_sample_kernel.cu",
    ]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise RuntimeError(f"Qwen3-TTS HIP sampler sources are missing: {missing}")

    build_dir_env = os.getenv("QWEN3_TTS_HIP_TOPK_SAMPLER_BUILD_DIR")
    build_directory = None
    if build_dir_env:
        build_directory = Path(build_dir_env)
        build_directory.mkdir(parents=True, exist_ok=True)

    verbose = os.getenv("QWEN3_TTS_HIP_TOPK_SAMPLER_VERBOSE") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[str(path) for path in sources],
        build_directory=str(build_directory) if build_directory is not None else None,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=verbose,
        with_cuda=True,
    )
