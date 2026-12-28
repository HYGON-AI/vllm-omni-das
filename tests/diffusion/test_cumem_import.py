# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import builtins

import pytest

import vllm_omni.patch as omni_patch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_hip_skips_cuda_allocator_import(monkeypatch):
    original_import = builtins.__import__

    def guard_import(name, *args, **kwargs):
        if name == "vllm.device_allocator" or name.startswith("vllm.device_allocator."):
            pytest.fail(f"Unexpected allocator import on HIP: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(omni_patch.torch.version, "hip", "6.0")
    monkeypatch.setattr(builtins, "__import__", guard_import)
    omni_patch._patch_cumem_free_callback_cuda()


@pytest.mark.parametrize(
    ("rocm", "message", "should_raise"),
    [
        (True, "libcudart is not loaded in the current process, try setting VLLM_CUDART_SO_PATH", False),
        (False, "libcudart is not loaded in the current process", True),
        (True, "unexpected allocator assertion", True),
    ],
)
def test_cumem_import_assertion(monkeypatch, rocm, message, should_raise):
    monkeypatch.setattr(omni_patch.torch.version, "hip", None)
    original_import = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name == "vllm.device_allocator":
            raise AssertionError(message)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(omni_patch, "_cumem_platform_is_rocm", lambda: rocm)
    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", import_module)
        if should_raise:
            with pytest.raises(AssertionError, match=message):
                omni_patch._patch_cumem_free_callback_cuda()
        else:
            omni_patch._patch_cumem_free_callback_cuda()
