# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Require the wheel's HCU base stack and two working accelerators."""

import importlib.metadata
import json
import platform
import sys
from pathlib import Path


def main():
    expected = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    packages = set(expected) - {"python", "image", "dtk"}
    actual = {name: importlib.metadata.version(name) for name in packages}
    actual["python"] = platform.python_version()
    expected_versions = {name: value for name, value in expected.items() if name not in {"image", "dtk"}}
    print(f"Build environment: {expected_versions}", flush=True)
    print(f"Test environment: {actual}", flush=True)
    if actual != expected_versions:
        raise RuntimeError("Test image must preserve the build's Python, torch, vLLM and HCU runtime versions")

    # Preserve the supplied evaluation's audio loading/resampling implementation.
    import librosa  # noqa: F401, TID251
    import soundfile  # noqa: F401
    import torch
    import yaml
    from transformers import Qwen3OmniMoeProcessor  # noqa: F401
    from vllm.config.attention import AttentionConfig
    from vllm.platforms import current_platform

    deploy = yaml.safe_load(Path(sys.argv[2]).read_text(encoding="utf-8"))
    for stage in deploy["stages"]:
        backend = stage.get("attention_backend")
        if backend is not None:
            resolved = AttentionConfig.validate_backend_before(backend)
            print(f"Stage {stage['stage_id']} attention backend validated: {resolved}", flush=True)

    count = torch.accelerator.device_count()
    if not torch.cuda.is_available() or count < 2:
        raise RuntimeError("The TP2 accuracy job needs at least two working HCU devices")
    for index in range(count):
        print(f"Device {index}: {current_platform.get_device_name(index)}", flush=True)
    assert torch.ones(1, device=f"{current_platform.device_type}:0").item() == 1


if __name__ == "__main__":
    main()
