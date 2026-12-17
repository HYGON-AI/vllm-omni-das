# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for non-destructive copyright and license checks."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HOOK_PATH = Path(__file__).resolve().parents[2] / "tools/pre_commit/check_spdx_header.py"
LICENSE = "SPDX-License-Identifier: Apache-2.0"
OMNI_COPYRIGHT = "SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project"
UPSTREAM_COPYRIGHT = "SPDX-FileCopyrightText: Copyright contributors to the vLLM project"
HYGON_COPYRIGHT = "Copyright (c) 2026 Hygon Information Technology Co., Ltd."


@pytest.fixture(scope="module")
def hook():
    spec = importlib.util.spec_from_file_location("check_spdx_header", HOOK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("suffix,prefix", [(".py", "#"), (".pyi", "#"), (".sh", "#"), (".rs", "//"), (".proto", "//")])
@pytest.mark.parametrize(
    "copyright_text",
    [
        OMNI_COPYRIGHT,
        UPSTREAM_COPYRIGHT,
        HYGON_COPYRIGHT,
        "Copyright (c) 2025-2026 Hygon Information Technology Co., Ltd.",
        "SPDX-FileCopyrightText: Copyright 2026 Example contributors",
        f"{UPSTREAM_COPYRIGHT}\n{{prefix}} {HYGON_COPYRIGHT}",
        "Copyright 2025 The vLLM-Omni team.",
        "Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.",
        "Copyright (c) 2025 Example contributors",
        "Copyright © 2025 Example contributors",
        "Copyright (c) 2024-2025 Example contributors",
        "Copyright (c) 2024, 2025 Example contributors",
    ],
)
def test_accepts_existing_declarations(hook, tmp_path, suffix, prefix, copyright_text):
    source = tmp_path / f"source{suffix}"
    source.write_text(f"{prefix} {LICENSE}\n{prefix} {copyright_text.format(prefix=prefix)}\n", encoding="utf-8")
    before = source.read_bytes()
    assert hook.check_spdx_header_status(source) == hook.SPDXStatus.COMPLETE
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    "content,status",
    [
        ("", "EMPTY"),
        ("print('hello')\n", "MISSING_BOTH"),
        (f"# {LICENSE}\n", "MISSING_COPYRIGHT"),
        (f"# {UPSTREAM_COPYRIGHT}\n", "MISSING_LICENSE"),
        (f"# {HYGON_COPYRIGHT}\n", "MISSING_LICENSE"),
        ("# Modified by Hygon Information Technology Co., Ltd., 2026.\n", "MISSING_BOTH"),
        (f"# {LICENSE}\n# SPDX-FileCopyrightText:   \n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# SPDX-FileCopyrightText: NONE\n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# SPDX-FileCopyrightText: NOASSERTION\n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# Copyright (c) Hygon Information Technology Co., Ltd.\n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# Copyright 2025\n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# Copyright (c) 2025\n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# Copyright 2025    \n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# Copyright notice pending\n", "MISSING_COPYRIGHT"),
        (f"# {LICENSE}\n# Modified by Example contributors, 2025.\n", "MISSING_COPYRIGHT"),
        (f"# SPDX-License-Identifier: MIT\n# {UPSTREAM_COPYRIGHT}\n", "MISSING_LICENSE"),
        (f'LICENSE = "{LICENSE}"\nCOPYRIGHT = "{OMNI_COPYRIGHT}"\n', "MISSING_BOTH"),
    ],
)
def test_missing_declarations_remain_errors(hook, tmp_path, content, status):
    source = tmp_path / "source.py"
    source.write_text(content, encoding="utf-8")
    assert hook.check_spdx_header_status(source) == getattr(hook.SPDXStatus, status)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("suffix", [".py", ".sh"])
@pytest.mark.parametrize(
    "copyright_text",
    [
        OMNI_COPYRIGHT,
        UPSTREAM_COPYRIGHT,
        HYGON_COPYRIGHT,
        "Copyright 2025 The vLLM-Omni team.",
        "Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.",
        "",
    ],
)
def test_cli_never_changes_files(tmp_path, newline, suffix, copyright_text):
    source = tmp_path / f"source{suffix}"
    content = f"#!/usr/bin/env python3\n# {LICENSE}\n"
    if copyright_text:
        content += f"# {copyright_text}\n"
    content += "print('hello')\n"
    source.write_bytes(content.replace("\n", newline).encode())
    source.chmod(0o755)
    before = source.read_bytes()
    mode = source.stat().st_mode
    result = subprocess.run([sys.executable, str(HOOK_PATH), str(source)], capture_output=True, text=True)
    assert result.returncode == (0 if copyright_text else 1), result.stdout + result.stderr
    assert source.read_bytes() == before
    assert source.stat().st_mode == mode
    if not copyright_text:
        assert "missing copyright" in result.stdout
        assert "files were not modified" in result.stdout


def test_cli_reports_all_missing_fields_without_editing(tmp_path):
    contents = ["print('hello')\n", f"# {LICENSE}\n", f"# {UPSTREAM_COPYRIGHT}\n"]
    sources = [tmp_path / f"source_{index}.py" for index in range(len(contents))]
    for source, content in zip(sources, contents):
        source.write_text(content, encoding="utf-8")
    result = subprocess.run([sys.executable, str(HOOK_PATH), *map(str, sources)], capture_output=True, text=True)
    assert result.returncode == 1
    for source, content, description in zip(sources, contents, ["license and copyright", "copyright", "license"]):
        assert f"{source}: missing {description}" in result.stdout
        assert source.read_bytes() == content.encode()


def test_cli_ignores_unsupported_files(tmp_path):
    source = tmp_path / "README.md"
    source.write_text("No source header\n", encoding="utf-8")
    result = subprocess.run([sys.executable, str(HOOK_PATH), str(source)], capture_output=True, text=True)
    assert result.returncode == 0
    assert source.read_text(encoding="utf-8") == "No source header\n"


def test_existing_vision_encoder_notices_are_preserved(hook):
    source = HOOK_PATH.parents[2] / "vllm_omni/model_executor/models/ming_flash_omni/vision_encoder.py"
    before = source.read_bytes()
    assert b"Copyright 2025 The vLLM-Omni team." in before
    assert b"Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved." in before
    assert hook.check_spdx_header_status(source) == hook.SPDXStatus.COMPLETE
    assert source.read_bytes() == before
