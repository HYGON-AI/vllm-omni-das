# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import builtins
import sys
from types import SimpleNamespace

import pytest

import vllm_omni.patch as omni_patch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_hip_patches_available_allocator_on_shutdown(monkeypatch):
    class Allocator:
        def _python_free_callback(self, ptr):
            return self.pointer_to_data.pop(ptr).handle

    allocator = Allocator.instance = Allocator()
    handle = (0, 4096, 1234, [1])
    ptr = handle[2]
    allocator.pointer_to_data = {ptr: SimpleNamespace(handle=handle, is_asleep=False, cpu_backup_tensor=None)}
    released = []
    cumem = SimpleNamespace(CuMemAllocator=Allocator, cumem_available=True, unmap_and_release=released.append)
    monkeypatch.setitem(sys.modules, "vllm.device_allocator", SimpleNamespace(cumem=cumem))
    monkeypatch.setitem(sys.modules, "vllm.device_allocator.cumem", cumem)
    monkeypatch.setattr(omni_patch, "_cumem_platform_is_rocm", lambda: True)
    monkeypatch.setattr(omni_patch.torch.version, "hip", "6.0")

    omni_patch._patch_cumem_free_callback_cuda()
    assert omni_patch.release_cumem_allocations_for_shutdown(allocator) == handle[1]
    assert released == [handle]
    assert allocator._python_free_callback(ptr) == (*handle[:3], [])
    with pytest.raises(KeyError):
        allocator._python_free_callback(ptr)


@pytest.mark.parametrize(
    ("hip", "rocm", "message", "should_raise"),
    [
        ("6.0", False, "libcudart is not loaded in the current process, try setting VLLM_CUDART_SO_PATH", False),
        (None, True, "libcudart is not loaded in the current process", False),
        (None, False, "libcudart is not loaded in the current process", True),
        ("6.0", True, "unexpected allocator assertion", True),
    ],
)
def test_cumem_import_assertion(monkeypatch, hip, rocm, message, should_raise):
    monkeypatch.setattr(omni_patch.torch.version, "hip", hip)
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
