# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Instance-local causal-convolution dispatch for MAGI-2's ROCm encoder."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import update_wrapper
from types import FunctionType, MethodType

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


class _CausalConvDispatch:
    """Remember a missing device kernel, while propagating all other failures."""

    def __init__(self, optimized: Callable[..., torch.Tensor]) -> None:
        self.optimized = optimized
        self.reference = inspect.unwrap(optimized)
        if self.reference is optimized:
            raise RuntimeError("Qwen3.5 causal convolution has no inspectable reference implementation")
        self.reference_devices: set[torch.device] = set()

    def __call__(self, hidden_states: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if hidden_states.device.type != "cpu" and hidden_states.device not in self.reference_devices:
            try:
                return self.optimized(hidden_states, *args, **kwargs)
            except RuntimeError as exc:
                # A missing architecture image does not execute a kernel or
                # modify the update state. OOM, shape and other errors escape.
                if "no kernel image is available for execution on the device" not in str(exc):
                    raise
                self.reference_devices.add(hidden_states.device)
                logger.warning_once(
                    "MAGI-2 Qwen3.5 %s has no kernel image on %s; using its PyTorch reference",
                    self.optimized.__name__,
                    hidden_states.device,
                )
        if kwargs.get("cu_seqlens") is not None or kwargs.get("seq_idx") is not None:
            raise ValueError("Qwen3.5 reference causal convolution does not support packed sequences")
        return self.reference(hidden_states, *args, **kwargs)


def configure_qwen35_causal_conv(model: nn.Module) -> int:
    """Bind a scoped forward without mutating Transformers module globals.

    Transformers currently calls its decorated convolution functions as module
    globals, with no per-layer injection point. Clone only that function's
    globals for this encoder, keeping its body and Accelerate hooks intact.
    Other Qwen models and non-ROCm execution keep their original dispatch.
    """
    if not current_omni_platform.is_rocm():
        return 0
    from transformers.integrations.accelerate import force_accelerate_hooks
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35

    targets = [m for m in model.modules() if isinstance(m, qwen35.Qwen3_5GatedDeltaNet)]
    targets = [m for m in targets if not getattr(m, "_magi2_causal_conv_configured", False)]
    if not targets:
        return 0
    original = inspect.unwrap(qwen35.Qwen3_5GatedDeltaNet.forward)
    required = {"causal_conv1d_fn", "causal_conv1d_update"}
    if not required.issubset(original.__code__.co_names):
        raise RuntimeError("Unsupported Transformers Qwen3.5 forward: causal convolution injection points changed")
    namespace = dict(original.__globals__)
    for name in required:
        namespace[name] = _CausalConvDispatch(namespace[name])
    local_forward = FunctionType(
        original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
    )
    local_forward.__kwdefaults__ = original.__kwdefaults__
    update_wrapper(local_forward, original)
    forward = force_accelerate_hooks("conv1d")(local_forward)
    for module in targets:
        module.forward = MethodType(forward, module)
        module._magi2_causal_conv_configured = True
    logger.info("MAGI-2 configured instance-local Qwen3.5 causal convolution dispatch for %d layers", len(targets))
    return len(targets)
