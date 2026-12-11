# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — verified recording archive packaging

"""Package verified recording outputs with byte ceilings and cooperative cancellation."""

import os
import stat
from collections.abc import Callable
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

_MEMBER_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)


def archive_recording(
    work: Path,
    archive: Path,
    maximum: int,
    checkpoint: Callable[[], None],
    *,
    roots: tuple[str, ...],
    compressed: bool = False,
    max_uncompressed_bytes: int | None = None,
) -> None:
    """Stream a verified package under independent decoded and download ceilings."""
    # Each separately verified closure is at most the recording job's byte budget.
    input_limit = (
        max_uncompressed_bytes
        if max_uncompressed_bytes is not None
        else (2 * maximum if compressed else maximum)
    )
    consumed = 0
    compression = ZIP_DEFLATED if compressed else ZIP_STORED
    with (
        archive.open("xb") as output,
        ZipFile(
            output, "w", compression=compression, compresslevel=1 if compressed else None
        ) as zip_file,
    ):
        for name in roots:
            root = work / name
            if root.is_symlink():
                raise ValueError("Event import output contains an unexpected link")
            members = sorted(root.rglob("*")) if root.is_dir() else [root]
            for file in members:
                checkpoint()
                if file.is_symlink():
                    raise ValueError("Event import output contains an unexpected link")
                if file.is_dir():
                    continue
                if not file.is_file():
                    raise ValueError("Event import output is not an ordinary file")
                # Open without following a link or waiting on a FIFO, and require the opened
                # member to be an ordinary file, so a replacement after the check is refused.
                descriptor = os.open(file, _MEMBER_OPEN_FLAGS)
                with os.fdopen(descriptor, "rb") as source:
                    if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                        raise ValueError("Event import output is not an ordinary file")
                    with zip_file.open(file.relative_to(work).as_posix(), "w") as member:
                        while chunk := source.read(64 << 10):
                            checkpoint()
                            consumed += len(chunk)
                            if consumed > input_limit:
                                raise ValueError(
                                    "Event import package exceeds its uncompressed byte budget"
                                )
                            if not compressed and output.tell() + len(chunk) > maximum:
                                raise ValueError("Event import package exceeds its download budget")
                            member.write(chunk)
                            if compressed and output.tell() > maximum:
                                raise ValueError("Event import package exceeds its download budget")
    if archive.stat().st_size > maximum:
        raise ValueError("Event import package exceeds its download budget")
