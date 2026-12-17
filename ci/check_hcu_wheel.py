# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Validate the repaired wheel without importing GPU/runtime dependencies."""

import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def main() -> None:
    output_dir = Path(sys.argv[1])
    expected = Version(sys.argv[2])
    wheels = list(output_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"Expected one repaired wheel, got {wheels}")
    wheel = wheels[0]
    name, version, _, _ = parse_wheel_filename(wheel.name)
    if name != "vllm-omni" or version.public != expected.public or "dtk2610" not in (version.local or ""):
        raise ValueError(f"Unexpected wheel name/version: {wheel.name}")
    with zipfile.ZipFile(wheel) as archive:
        bad_file = archive.testzip()
        if bad_file is not None:
            raise ValueError(f"Corrupt wheel member: {bad_file}")
        metadata_paths = [path for path in archive.namelist() if path.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ValueError(f"Expected one METADATA entry, got {metadata_paths}")
        metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
    if canonicalize_name(metadata["Name"]) != name or Version(metadata["Version"]) != version:
        raise ValueError("Wheel filename and METADATA disagree")
    dependencies = {Requirement(value).name for value in metadata.get_all("Requires-Dist", [])}
    if "onnxruntime" not in dependencies or "onnxruntime-rocm" in dependencies:
        raise ValueError("HCU wheel must depend on the DTK ONNX Runtime, not upstream onnxruntime-rocm")
    print(f"Validated repaired wheel: {wheel}")


if __name__ == "__main__":
    main()
