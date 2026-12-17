# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fail before inference if the runtime differs from the wheel's build stack."""

import importlib.metadata
import json
import sys
from pathlib import Path


def main():
    expected = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    actual = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": importlib.metadata.version("torch"),
        "vllm": importlib.metadata.version("vllm"),
        "transformers": importlib.metadata.version("transformers"),
    }
    print(f"Build environment: {expected}", flush=True)
    print(f"Test environment: {actual}", flush=True)
    if actual != expected:
        raise RuntimeError("Test image must match the build's Python, torch, vllm and transformers versions")

    # Preserve the supplied evaluation's audio loading/resampling implementation.
    import librosa  # noqa: F401, TID251
    import numpy  # noqa: F401
    import soundfile  # noqa: F401
    import torch
    from transformers import Qwen3OmniMoeProcessor  # noqa: F401

    if not torch.cuda.is_available() or torch.accelerator.device_count() < 2:
        raise RuntimeError("The TP2 accuracy job needs at least two visible HCU devices")
    for index in range(torch.accelerator.device_count()):
        print(f"Device {index}: {torch.cuda.get_device_name(index)}", flush=True)


if __name__ == "__main__":
    main()
