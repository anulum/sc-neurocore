# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio workspace revision schema and durable writes

"""The shape of a saved workspace, and how it reaches the disk intact.

A workspace used to be one file that every save truncated and rewrote in
place. A write that failed part-way — a full disk, a quota, a killed process —
left a shorter file of valid-looking bytes and destroyed the revision that was
already there. Measured with a real ``RLIMIT_FSIZE`` refusal: a 156-byte
workspace became 65,536 bytes of unterminated JSON, and loading it raised.

So a revision is written to a sibling temporary file, flushed, ``fsync``ed and
then ``os.replace``d into place. Replace is atomic on POSIX: a reader sees the
old bytes or the new ones, never half of either, and a failure before the
replace leaves the previous revision untouched.

Revisions themselves are immutable. A save adds one; nothing rewrites an
existing revision file, so the history a user can go back to is exactly the
history they wrote.
"""

from __future__ import annotations

import errno
import json
import os
import tempfile
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

WORKSPACE_SCHEMA_VERSION = "studio.workspace.v1"
SCHEMA_VERSION = 1

#: Project payload version every revision carries. The evidence bundle
#: contract requires it alongside the name, timestamp and state, so a revision
#: is a valid project payload as well as a workspace document.
PROJECT_PAYLOAD_VERSION = "0.3.0"

#: Blocks of Studio state a revision carries. Named rather than inferred, so a
#: save that silently forgot the network graph or the hardware profile is a
#: test failure and not an unnoticed loss.
WORKSPACE_STATE_BLOCKS = (
    "experiment",
    "graph",
    "candidates",
    "analysis_refs",
    "run_refs",
    "hardware_profile",
)


class WorkspaceSchemaError(ValueError):
    """Raised when a stored workspace cannot be read as one.

    Its text says what is wrong, and never what is stored or where.
    """

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {"error": "workspace_unreadable", "reason": f"{self}. Nothing was changed."}


def migrate_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """Bring one stored workspace document forward to this schema.

    Parameters
    ----------
    document : Mapping[str, Any]
        The parsed contents of a revision file, or a legacy single-file
        project payload.

    Returns
    -------
    dict[str, Any]
        The document at the current schema version.

    Raises
    ------
    WorkspaceSchemaError
        The document is not an object, is missing its state, or carries an
        invalid or newer schema number. Only exact integer values are accepted.
        Integer text from earlier writers remains readable. Refusing newer
        schemas prevents the loss of fields this build does not understand.
    """
    if not isinstance(document, Mapping):
        raise WorkspaceSchemaError("a workspace document must be an object")
    stored = document.get("schema_version")
    if stored is None:
        # A legacy project payload: one flat file with name/saved_at/version
        # and a state object. It becomes revision content unchanged, so the
        # save that follows it is the first immutable revision.
        state = document.get("state")
        if not isinstance(state, Mapping):
            raise WorkspaceSchemaError("a legacy project payload must carry a 'state' object")
        return {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "schema_number": SCHEMA_VERSION,
            "migrated_from": "studio.project-save.v0",
            "name": document.get("name"),
            "saved_at": document.get("saved_at"),
            "version": document.get("version") or PROJECT_PAYLOAD_VERSION,
            "state": dict(state),
        }
    if stored != WORKSPACE_SCHEMA_VERSION:
        raise WorkspaceSchemaError(
            f"the workspace has another schema than {WORKSPACE_SCHEMA_VERSION}, which this "
            "build reads. Upgrade the package rather than downgrading the workspace"
        )
    stored_number = document.get("schema_number", SCHEMA_VERSION)
    try:
        number = int(stored_number)
    except (OverflowError, TypeError, ValueError) as exc:
        raise WorkspaceSchemaError("the workspace schema number must be an integer") from exc
    if isinstance(stored_number, bool) or (
        isinstance(stored_number, float) and stored_number != number
    ):
        raise WorkspaceSchemaError("the workspace schema number must be an integer")
    if number > SCHEMA_VERSION:
        raise WorkspaceSchemaError(
            f"the workspace has a later schema number than {SCHEMA_VERSION}, the last that this "
            "build reads. Upgrade the package rather than downgrading the workspace"
        )
    if not isinstance(document.get("state"), Mapping):
        raise WorkspaceSchemaError("a workspace document must carry a 'state' object")
    return dict(document)


def dump_canonical(document: Mapping[str, Any]) -> str:
    """Serialise a workspace document deterministically."""
    return json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def flush_directory(directory: Path) -> None:
    """Make a new name in a directory survive a power loss.

    A filesystem that reports that it cannot do this is accepted.

    Parameters
    ----------
    directory : Path
        Directory in which a file was created or replaced.

    Raises
    ------
    OSError
        The directory cannot be opened, or its synchronisation failed.
    """
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    finally:
        os.close(descriptor)


def write_atomic(path: Path, payload: str) -> None:
    """Write one file so a reader never sees a partial one.

    The payload goes to a temporary file beside the target, is flushed and
    ``fsync``ed, and is then moved into place with ``os.replace``. Directory
    sync makes the rename durable where the filesystem supports it. A
    filesystem which reports that it lacks directory sync still receives the
    atomic rename. A failure before the replace leaves the old file untouched
    and removes the temporary one.

    Parameters
    ----------
    path : Path
        Target file. Its parent directory must exist.
    payload : str
        Complete file contents.

    Raises
    ------
    BaseException
        On any failure, after the temporary file was removed.

    Notes
    -----
    A called function raises ``OSError``: a write, replace or directory sync failed. Once a replace
    has succeeded the new file may already be visible even if syncing fails.
    """
    directory = path.parent
    # A part of the name, because the longest one that a file may have leaves no room for more.
    descriptor, name = tempfile.mkstemp(dir=directory, prefix=f".{path.name[:32]}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    flush_directory(directory)


def parse_document(path: Path, *, directory: int | None = None) -> Any:
    """Read one stored file as the JSON value it holds, before any migration.

    Parameters
    ----------
    path : Path
        File to read.
    directory : int | None, default=None
        Descriptor of an open directory that ``path`` is relative to. The reader stays in
        that directory even when it is moved meanwhile.

    Returns
    -------
    Any
        The parsed contents.

    Raises
    ------
    WorkspaceSchemaError
        The file is unreadable or is not JSON. The message never contains the path.
    """
    try:
        with open(path, encoding="utf-8", opener=partial(os.open, dir_fd=directory)) as handle:
            raw = handle.read()
    except UnicodeDecodeError as exc:
        raise WorkspaceSchemaError("the workspace revision is not valid UTF-8") from exc
    except OSError as exc:
        raise WorkspaceSchemaError(
            f"the workspace revision could not be read ({exc.strerror})"
        ) from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WorkspaceSchemaError(f"the workspace revision is not valid JSON ({exc.msg})") from exc
    except (ValueError, RecursionError) as exc:
        raise WorkspaceSchemaError(
            "the workspace revision holds a number too long or data nested too deeply to read"
        ) from exc


def read_document(path: Path, *, directory: int | None = None) -> dict[str, Any]:
    """Read and migrate one stored workspace document.

    Parameters
    ----------
    path : Path
        File to read.
    directory : int | None, default=None
        Descriptor of an open directory that ``path`` is relative to.

    Returns
    -------
    dict[str, Any]
        The document at the current schema version.

    Notes
    -----
    A called function raises ``WorkspaceSchemaError``: the file is unreadable, is not JSON, or is
    not a workspace this build understands. The message never contains the path.
    """
    return migrate_document(parse_document(path, directory=directory))


def head_revision(head: Mapping[str, Any]) -> int:
    """Return the current revision that a workspace head names.

    Parameters
    ----------
    head : Mapping[str, Any]
        The parsed head document.

    Returns
    -------
    int
        The positive number of the current revision.

    Raises
    ------
    WorkspaceSchemaError
        The head names no positive integer revision.
    """
    revision = head["state"].get("revision")
    if type(revision) is not int or revision < 1:
        raise WorkspaceSchemaError("the workspace head must name a positive integer revision")
    return revision


__all__ = [
    "PROJECT_PAYLOAD_VERSION",
    "SCHEMA_VERSION",
    "WORKSPACE_SCHEMA_VERSION",
    "WORKSPACE_STATE_BLOCKS",
    "WorkspaceSchemaError",
    "dump_canonical",
    "head_revision",
    "migrate_document",
    "read_document",
    "write_atomic",
]
