# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# Copyright 2024 xDiT team.
# Adapted from
# https://github.com/xdit-project/xDiT/blob/main/xfuser/envs.py
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    MASTER_ADDR: str = ""
    MASTER_PORT: int | None = None
    CUDA_HOME: str | None = None
    LOCAL_RANK: int = 0
    VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS: str | None = None
    VLLM_OMNI_DLO_PIN_STAGING_MEMORY: str | None = None
    VLLM_OMNI_DLO_DEFER_PREFETCH: bool = False
    VLLM_OMNI_DLO_CPU_PREPACK_GIB: str = "0"

environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Runtime Env Vars ==================
    # used in distributed environment to determine the master address
    "MASTER_ADDR": lambda: os.getenv("MASTER_ADDR", ""),
    # used in distributed environment to manually set the communication port
    "MASTER_PORT": lambda: int(os.getenv("MASTER_PORT", "0")) if "MASTER_PORT" in os.environ else None,
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # local rank of the process in the distributed setting, used to determine
    # the GPU device id
    "LOCAL_RANK": lambda: int(os.environ.get("LOCAL_RANK", "0")),
    # Queue current block compute before staging the next rank-local mmap block.
    "VLLM_OMNI_DLO_DEFER_PREFETCH": lambda: os.getenv("VLLM_OMNI_DLO_DEFER_PREFETCH", "0") == "1",
    # Opt-in per-worker pinned prepack cache; zero retains bounded mmap staging.
    "VLLM_OMNI_DLO_CPU_PREPACK_GIB": lambda: os.getenv("VLLM_OMNI_DLO_CPU_PREPACK_GIB", "0"),
    # Override only the two bounded rank-local mmap staging slots.
    # Unset inherits the offload pin policy; the allocator validates 0/1.
    "VLLM_OMNI_DLO_PIN_STAGING_MEMORY": lambda: os.environ.get("VLLM_OMNI_DLO_PIN_STAGING_MEMORY"),
    # Minimum rotary-table span (B*S positions) at which consumers of the shared
    # fused_qk_norm_rope op take the fused path instead of their eager chain;
    # "0" = always fuse; unset = each consumer's own measured default. Raw
    # string or None; validated by fused_qk_norm_rope_min_tokens().
    "VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS": lambda: os.environ.get("VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS", None),
}


class PackagesEnvChecker:
    """Singleton class for checking package availability."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        packages_info = {}
        packages_info["has_flash_attn"] = self._check_flash_attn()
        self.packages_info = packages_info

    def _check_flash_attn(self) -> bool:
        """Check if flash attention is available and compatible."""
        platform = current_omni_platform

        if platform.get_device_count() == 0:
            return False

        return platform.has_flash_attn_package()

    def get_packages_info(self) -> dict:
        """Get the packages info dictionary."""
        return self.packages_info


PACKAGES_CHECKER = PackagesEnvChecker()


def __getattr__(name):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
