# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What the stored files of a workspace record

"""Say what the stored files of a workspace record: which revisions, and when.

The number of revisions, the history, the number of the next save and every reader of one
revision use the same directory. They follow the rules of this module, so they always agree:

* revision ``N`` is the file ``N.json``, with the number as the store writes it. A file with
  another name, such as a copy called ``02.json``, is no revision and is left alone;
* the file must state that it is revision ``N`` of this workspace. One copied from another
  number or another workspace is not taken for what its place says;
* a revision that cannot be read is left out, and the others stay;
* a save time that is not a finite number is no time;
* the oldest stored revision tells one workspace from another that has its name later.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import Any

from sc_neurocore.studio.workspace_schema import (
    WorkspaceSchemaError,
    migrate_document,
    parse_document,
)

REVISION_SUFFIX = ".json"

_WRITTEN_NUMBER = re.compile("0|[1-9][0-9]*")
#: Fields that only a revision has. A project payload from before revisions has none of them.
_REVISION_FIELDS = frozenset(
    ("schema_version", "schema_number", "revision", "parent", "adopted_from", "migrated_from")
)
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


def read_revision(
    path: Path, name: str, number: int, *, directory: int | None = None
) -> dict[str, Any]:
    """Read one stored revision and check that it is the one its place says.

    Parameters
    ----------
    path : Path
        File of the revision.
    name : str
        Name of the workspace that holds it.
    number : int
        The number in the file's name.
    directory : int | None, default=None
        Descriptor of an open directory that ``path`` is relative to.

    Returns
    -------
    dict[str, Any]
        The document at the current schema version. A project payload from before revisions
        states no number and may lack the name; it is taken by its place.

    Raises
    ------
    WorkspaceSchemaError
        The file cannot be read, or it does not state its schema, this workspace and this
        number.
    """
    stored = parse_document(path, directory=directory)
    document = migrate_document(stored)
    from_before_revisions = _REVISION_FIELDS.isdisjoint(stored)
    if not from_before_revisions:
        stated = stored.get("revision")
        if stored.get("schema_version") is None:
            raise WorkspaceSchemaError("the workspace revision does not state its schema")
        if type(stated) is not int or stated != number:
            raise WorkspaceSchemaError(
                "the workspace revision holds an inconsistent revision number"
            )
    if stored.get("name") != name and not (from_before_revisions and stored.get("name") is None):
        raise WorkspaceSchemaError("the workspace revision holds an inconsistent project name")
    return document


def readable_revisions(
    directory: Path, name: str, *, workspace: int | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield the number and the document of each revision that can be read, oldest first.

    Parameters
    ----------
    directory : Path
        The directory of the revisions.
    name : str
        Name of the workspace that holds them.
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
                document = read_revision(
                    Path(f"{number}{REVISION_SUFFIX}"), name, number, directory=revisions
                )
            except WorkspaceSchemaError:
                continue
            yield number, document
    finally:
        os.close(revisions)


def project_identity(directory: Path, *, workspace: int | None = None) -> str | None:
    """Return what tells this workspace from another one that has its name later.

    It is the digest of the oldest stored revision file, which holds the first state and the
    time of its save and is never written again. Nothing is stored for it, so it is the same
    for a workspace that another release wrote or continues, and it goes with the directory
    to the trash and back.

    Parameters
    ----------
    directory : Path
        The directory of the revisions.
    workspace : int | None, default=None
        Descriptor of an open directory that ``directory`` is relative to.

    Returns
    -------
    str | None
        SHA-256 of the bytes of the file with the lowest number, whatever they hold. None
        when there is no such file or the system refuses to read it.
    """
    try:
        revisions = os.open(directory, _DIRECTORY, dir_fd=workspace)
    except OSError:
        return None
    try:
        numbers = revision_numbers(revisions)
        if not numbers:
            return None
        oldest = f"{numbers[0]}{REVISION_SUFFIX}"
        with open(oldest, "rb", opener=partial(os.open, dir_fd=revisions)) as stored:
            return hashlib.file_digest(stored, "sha256").hexdigest()
    except OSError:
        return None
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
    "project_identity",
    "read_revision",
    "readable_revisions",
    "recorded_time",
    "revision_numbers",
    "written_number",
]
