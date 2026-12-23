# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The list of stored Studio workspaces

"""List the stored workspaces without holding any of them.

The listing reads what is stored and writes nothing, so it needs no lock:

* a save stores its revision before it replaces the head in one step, and no stored
  revision ever changes, so a head always names a complete revision;
* each workspace is read through one open directory. Moving it to the trash, restoring it
  or saving another one under its name does not change what that directory holds, so the
  owner, the revision and the time in one entry always belong to one workspace.

A workspace that another writer holds is therefore listed like every other one, and what is
stored in one workspace never keeps the others off the list.
"""

from __future__ import annotations

import math
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sc_neurocore.studio.workspace_lock import LOCK_DIR, lock_path
from sc_neurocore.studio.workspace_schema import (
    WorkspaceSchemaError,
    head_revision,
    read_document,
)
from sc_neurocore.studio.workspace_store import (
    HEAD_FILE,
    LEGACY_SUFFIX,
    REVISIONS_DIR,
    TRASH_DIR,
    UNOWNED_OWNER,
    WorkspaceStore,
    _owner_allowed,
    _recorded_owner,
)

_DIRECTORY = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


def _recorded_time(document: Mapping[str, Any]) -> float | None:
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


def _count_readable_revisions(workspace: int, revisions_dir: str) -> int:
    """Count the stored revisions that can be read.

    Parameters
    ----------
    workspace : int
        Descriptor of the open workspace directory.
    revisions_dir : str
        Name of the directory that holds the revisions.

    Returns
    -------
    int
        The number of readable revisions, and zero when there is no such directory.
    """
    try:
        revisions = os.open(revisions_dir, _DIRECTORY, dir_fd=workspace)
    except OSError:
        return 0
    try:
        count = 0
        for path in map(Path, os.listdir(revisions)):
            if path.suffix != ".json" or not path.stem.isdigit():
                continue
            try:
                read_document(path, directory=revisions)
            except WorkspaceSchemaError:
                continue
            count += 1
        return count
    finally:
        os.close(revisions)


def _stored_entry(
    name: str, workspace: int, *, actor: str | None, is_admin: bool
) -> dict[str, object] | None:
    """Describe the workspace in an open directory.

    Parameters
    ----------
    name : str
        Workspace name.
    workspace : int
        Descriptor of the open workspace directory.
    actor : str | None
        Authenticated principal requesting the listing.
    is_admin : bool
        Whether the caller holds administrative privilege.

    Returns
    -------
    dict[str, object] | None
        The summary, or None when the directory holds no workspace or the caller may not
        see it. A head that cannot be read names no owner, so only a local caller or an
        administrator sees that entry.
    """
    try:
        if not stat.S_ISREG(os.stat(HEAD_FILE, dir_fd=workspace).st_mode):
            return None
    except OSError:
        return None
    revision: int | None = None
    saved_at: float | None = None
    try:
        head = read_document(Path(HEAD_FILE), directory=workspace)
        current = head_revision(head)
    except WorkspaceSchemaError:
        if not is_admin and actor is not None:
            return None
    else:
        if not _owner_allowed(_recorded_owner(head), actor=actor, is_admin=is_admin):
            return None
        try:
            saved_at = _recorded_time(
                read_document(Path(REVISIONS_DIR, f"{current}.json"), directory=workspace)
            )
            revision = current
        except WorkspaceSchemaError:
            # Listed without a revision, so that the damage is seen.
            pass
    return {
        "name": name,
        "revision": revision,
        "revision_count": _count_readable_revisions(workspace, REVISIONS_DIR),
        "saved_at": saved_at,
    }


def _entry(
    store: WorkspaceStore, name: str, *, actor: str | None, is_admin: bool
) -> dict[str, object] | None:
    """Describe one name of the project root.

    Parameters
    ----------
    store : WorkspaceStore
        Store being listed.
    name : str
        Directory name, or the name of a pre-revision file without its suffix.
    actor : str | None
        Authenticated principal requesting the listing.
    is_admin : bool
        Whether the caller holds administrative privilege.

    Returns
    -------
    dict[str, object] | None
        The summary, or None when the name is not listed for this caller.
    """
    try:
        lock_path(store.root, name)
    except ValueError:
        # No operation of the store can address such a name, so no workspace has it.
        return None
    if store.awaits_adoption(name):
        try:
            document = read_document(store.root / f"{name}{LEGACY_SUFFIX}")
        except WorkspaceSchemaError:
            return None
        if not _owner_allowed(UNOWNED_OWNER, actor=actor, is_admin=is_admin):
            return None
        return {
            "name": name,
            "revision": 1,
            "revision_count": 1,
            "saved_at": _recorded_time(document),
        }
    try:
        workspace = os.open(store.workspace_dir(name), _DIRECTORY)
    except OSError:
        # Not a directory, or moved to the trash since the root was read.
        return None
    try:
        return _stored_entry(name, workspace, actor=actor, is_admin=is_admin)
    finally:
        os.close(workspace)


def list_stored_workspaces(
    store: WorkspaceStore, *, actor: str | None = None, is_admin: bool = True
) -> tuple[dict[str, object], ...]:
    """Return one summary per workspace accessible to ``actor``, by name.

    Parameters
    ----------
    store : WorkspaceStore
        Store being listed.
    actor : str | None, default=None
        Authenticated principal requesting the listing.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.

    Returns
    -------
    tuple[dict[str, object], ...]
        ``name``, ``revision``, ``revision_count`` and ``saved_at`` of each workspace.
        ``revision`` and ``saved_at`` are ``None`` when the current revision cannot be
        read. A pre-revision file is listed as the revision 1 that its first opening makes
        of it; the listing itself writes nothing.
    """
    names: set[str] = set()
    for path in store.root.iterdir():
        if path.name.startswith(".") or path.name in (TRASH_DIR, LOCK_DIR):
            continue
        names.add(path.name)
        if path.name.endswith(LEGACY_SUFFIX):
            names.add(path.name.removesuffix(LEGACY_SUFFIX))
    entries = (_entry(store, name, actor=actor, is_admin=is_admin) for name in sorted(names))
    return tuple(entry for entry in entries if entry is not None)


__all__ = ["list_stored_workspaces"]
