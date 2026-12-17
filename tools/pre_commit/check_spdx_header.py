#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Require SPDX license headers on source files.

Preserve declared SPDX copyright holders and existing dated copyright notices,
including the HYGON template. Missing declarations are reported without
editing files: their license and ownership must be verified before adding them.
An accepted header is not proof of provenance or permission to redistribute.
"""

import re
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


@dataclass(frozen=True)
class HeaderStyle:
    """Comment syntax for an SPDX header."""

    comment_prefix: str


class SPDXStatus(Enum):
    """SPDX header status enumeration"""

    EMPTY = "empty"  # empty __init__.py
    COMPLETE = "complete"
    MISSING_LICENSE = "missing_license"  # Only has copyright line
    MISSING_COPYRIGHT = "missing_copyright"  # Only has license line
    MISSING_BOTH = "missing_both"  # Completely missing


LICENSE_TEXT = "SPDX-License-Identifier: Apache-2.0"
COPYRIGHT_PATTERN = re.compile(r"Copyright(?:\s+(?:\(c\)|©))?\s+[0-9]{4}(?:\s*[-,]\s*[0-9]{4})*\s+\S.*", re.IGNORECASE)
FILE_STYLES = {
    ".py": HeaderStyle("#"),
    ".pyi": HeaderStyle("#"),
    ".sh": HeaderStyle("#"),
    ".rs": HeaderStyle("//"),
    ".proto": HeaderStyle("//"),
}


def file_style(file_path):
    """Return the declared header style for a file."""
    suffix = Path(file_path).suffix
    try:
        return FILE_STYLES[suffix]
    except KeyError:
        raise ValueError(f"Unsupported file type: {file_path}") from None


def is_copyright_line(line, style):
    """Recognize declarations without inferring or changing their owner."""
    prefix = f"{style.comment_prefix} "
    if not line.startswith(prefix):
        return False
    declaration = line[len(prefix) :]
    spdx_prefix = "SPDX-FileCopyrightText:"
    if declaration.startswith(spdx_prefix):
        holder = declaration[len(spdx_prefix) :].strip()
        return bool(holder) and holder not in {"NONE", "NOASSERTION"}
    return COPYRIGHT_PATTERN.fullmatch(declaration) is not None


def check_spdx_header_status(file_path):
    """Check SPDX header status of the file"""
    style = file_style(file_path)
    license_line = f"{style.comment_prefix} {LICENSE_TEXT}"
    with open(file_path, encoding="UTF-8") as file:
        lines = file.readlines()
    if not lines:
        # Empty file
        return SPDXStatus.EMPTY

    has_license = False
    has_copyright = False

    # Check all lines for SPDX headers (not just the first two)
    for raw_line in lines:
        line = raw_line.strip()
        if line == license_line:
            has_license = True
        elif is_copyright_line(line, style):
            has_copyright = True

    # Determine status based on what we found
    if has_license and has_copyright:
        return SPDXStatus.COMPLETE
    elif has_license and not has_copyright:
        # Only has license line
        return SPDXStatus.MISSING_COPYRIGHT
    elif not has_license and has_copyright:
        # Only has copyright line
        return SPDXStatus.MISSING_LICENSE
    else:
        # Completely missing both lines
        return SPDXStatus.MISSING_BOTH


def main():
    """Main function"""
    files_missing_both = []
    files_missing_copyright = []
    files_missing_license = []

    for file_path in sys.argv[1:]:
        if Path(file_path).suffix not in FILE_STYLES:
            continue
        status = check_spdx_header_status(file_path)

        if status == SPDXStatus.MISSING_BOTH:
            files_missing_both.append(file_path)
        elif status == SPDXStatus.MISSING_COPYRIGHT:
            files_missing_copyright.append(file_path)
        elif status == SPDXStatus.MISSING_LICENSE:
            files_missing_license.append(file_path)
        else:
            continue

    missing_headers = files_missing_both + files_missing_copyright + files_missing_license
    if missing_headers:
        print("Missing header declarations (files were not modified):")
        for description, paths in (
            ("license and copyright", files_missing_both),
            ("copyright", files_missing_copyright),
            ("license", files_missing_license),
        ):
            for file_path in paths:
                print(f"  {file_path}: missing {description}")
        print("Verify provenance and preserve existing notices before adding declarations.")

    sys.exit(1 if missing_headers else 0)


if __name__ == "__main__":
    main()
