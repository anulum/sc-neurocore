# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What the stored files of a workspace record

"""Say what the stored files of a workspace record: which revisions, and when.

The number of revisions, the history and the number of the next save read the same
directory. They follow the rules of this module, so they always agree:

* revision ``N`` is the file ``N.json``, with the number as the store writes it. A file with
  another name, such as a copy called ``02.json``, is no revision and is left alone;
* a revision that cannot be read is left out, and the others stay;
* a save time that is not a finite number is no time.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from sc_neurocore.studio.workspace_schema import WorkspaceSchemaError, read_document

REVISION_SUFFIX = ".json"

_WRITTEN_NUMBER = re.compile("0|[1-9][0-9]*")
_DIRECTORY = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)


def written_number(text: str) -> int | None:
    """Return the number that the store writes as ``text``.

    Parameters
    ----------
    text : str
        Part of a file or directory name.

    Returns
    -------
    int | None
        The number, or None for a text that the store does not write: another spelling of a
        number (``02``, ``+2``), a digit of another script, or no number at all.
    """
    return int(text) if _WRITTEN_NUMBER.fullmatch(text) else None


def revision_numbers(directory: int | Path) -> list[int]:
    """Return the numbers of the stored revisions, lowest first.

    Parameters
    ----------
    directory : int | Path
        The directory of the revisions, or its open descriptor.

    Returns
    -------
    list[int]
        Every positive number ``N`` with a file ``N.json``, whether it can be read or not.
    """
    numbers = [
        written_number(name.removesuffix(REVISION_SUFFIX))
        for name in os.listdir(directory)
        if name.endswith(REVISION_SUFFIX)
    ]
    return sorted(number for number in numbers if number is not None and number > 0)


def readable_revisions(
    directory: Path, *, workspace: int | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield the number and the document of each revision that can be read, oldest first.

    Parameters
    ----------
    directory : Path
        The directory of the revisions.
    workspace : int | None, default=None
        Descriptor of an open directory that ``directory`` is relative to.

    Yields
    ------
    tuple[int, dict[str, Any]]
        A revision number and its document at the current schema version. There is none when
        the directory does not exist.
    """
    try:
        revisions = os.open(directory, _DIRECTORY, dir_fd=workspace)
    except OSError:
        return
    try:
        for number in revision_numbers(revisions):
            try:
                document = read_document(Path(f"{number}{REVISION_SUFFIX}"), directory=revisions)
            except WorkspaceSchemaError:
                continue
            yield number, document
    finally:
        os.close(revisions)


def recorded_time(document: Mapping[str, Any]) -> float | None:
    """Return when a document was saved, or None when it records no usable time.

    Parameters
    ----------
    document : Mapping[str, Any]
        A parsed revision or a pre-revision payload.

    Returns
    -------
    float | None
        The finite Unix timestamp. Text, a boolean, a number beyond the range of a float
        and the non-finite numbers that a JSON reader accepts are not a time.
    """
    value = document.get("saved_at")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        saved_at = float(value)
    except OverflowError:
        return None
    return saved_at if math.isfinite(saved_at) else None


__all__ = [
    "REVISION_SUFFIX",
    "readable_revisions",
    "recorded_time",
    "revision_numbers",
    "written_number",
]
