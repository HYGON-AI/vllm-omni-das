# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Check the runner's HCU device access before importing Omni/FlashAttention."""

import os
import stat
import sys
from pathlib import Path


def runtime_display_path(path: Path | str) -> str:
    return str(path).replace("libamdhip64", "HIP runtime")


def main() -> None:
    print(f"Python: {sys.version}", flush=True)
    for name in (
        "CI_RUNNER_DESCRIPTION",
        "LD_LIBRARY_PATH",
        "ROCM_PATH",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HSA_VISIBLE_DEVICES",
    ):
        print(f"{name}={os.environ.get(name, '<unset>')!r}", flush=True)

    nodes = [Path("/dev/kfd"), Path("/dev/mkfd"), *sorted(Path("/dev/dri").glob("renderD*"))]
    for path in nodes:
        if not path.exists():
            print(f"Device {path}: MISSING", flush=True)
            continue
        info = path.stat()
        mode = stat.filemode(info.st_mode)
        print(f"Device {path}: {mode}, read/write={os.access(path, os.R_OK | os.W_OK)}", flush=True)
    for root in (Path("/opt/hyhal"), Path("/opt/dtk/.hyhal")):
        for name in ("libamdhip64.so", "libhsa-runtime64.so", "libhydmi.so", "librocm_smi64.so.2"):
            for path in sorted(root.glob(f"**/{name}")):
                print(f"Library {runtime_display_path(path)} -> {runtime_display_path(path.resolve())}", flush=True)

    # Do not import vLLM, Omni, AITER or FlashAttention before this check.
    import torch

    print(f"torch={torch.__version__}, HIP={torch.version.hip}, module={torch.__file__}", flush=True)
    available = torch.cuda.is_available()
    count = torch.accelerator.device_count()
    print(f"GPU available={available}, device count={count}", flush=True)
    maps = Path("/proc/self/maps")
    if maps.exists():
        libraries = ("libamdhip64", "libhsa-runtime64", "libhydmi", "librocm_smi64")
        loaded = {line.split()[-1] for line in maps.read_text().splitlines() if any(n in line for n in libraries)}
        for path in sorted(loaded):
            print(f"Loaded runtime: {runtime_display_path(path)}", flush=True)
    if not available or count < 2:
        raise RuntimeError(
            "The test container cannot use two HCU devices. Check runner device mappings "
            "(/dev/kfd, /dev/mkfd, /dev/dri), permissions, visibility variables and driver library paths above."
        )
    for index in range(2):
        value = torch.ones(1, device=f"cuda:{index}").item()
        print(f"HCU {index}: device allocation OK ({value})", flush=True)


if __name__ == "__main__":
    main()
