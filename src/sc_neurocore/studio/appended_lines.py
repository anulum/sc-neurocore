# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — records on lines of their own
"""Append records to a file of lines so that each is whole on the disk, or not there at all."""

from __future__ import annotations

import os
from pathlib import Path

from sc_neurocore.studio.workspace_schema import flush_directory


def append_line(path: Path, line: bytes) -> None:
    """Add one line to a file, or leave the file as it was when that fails.

    A last line without its line feed is completed first, so that two records never share
    a line. The caller holds the lock of the file.

    Parameters
    ----------
    path : Path
        The file; it is made when it does not exist.
    line : bytes
        The record without a line feed.

    Raises
    ------
    OSError
        The line could not be written or synchronised; the file is as it was before.
    """
    with path.open("a+b", buffering=0) as handle:
        size = handle.seek(0, os.SEEK_END)
        handle.seek(max(size - 1, 0))
        joint = b"\n" if handle.read(1) not in (b"", b"\n") else b""
        rest = memoryview(joint + line + b"\n")
        try:
            while rest:
                rest = rest[handle.write(rest) :]
            os.fsync(handle.fileno())
            if not size:
                flush_directory(path.parent)
        except OSError:
            handle.truncate(size)
            raise
