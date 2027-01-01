# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio workspace lifecycle

"""Forking, deleting, restoring and moving a workspace between installations.

Saving a revision is one responsibility and lives in
:mod:`sc_neurocore.studio.workspace_store`; what happens to a whole workspace
is this one. The rule they share: nothing here overwrites a workspace that
already exists, and nothing removes one irrecoverably. Deleting moves the
directory aside, restoring brings it back only onto a free name, and forking
writes a new workspace rather than touching the one it copied.

Each of those checks is only worth as much as its atomicity, so deleting and
restoring hold the workspace the same way a save does: a delete that ran
between a save's head check and its write, or two restores racing onto one
free name, would defeat the check by walking through it. Forking and importing
need no lock of their own — they create their workspace through
:meth:`~sc_neurocore.studio.workspace_store.WorkspaceStore.save`, which holds
the destination.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from sc_neurocore.studio.workspace_lock import (
    LOCK_DIR,
    MAX_FILE_NAME_BYTES,
    entry_path,
    lock_path,
    name_fits,
)
from sc_neurocore.studio.workspace_records import (
    project_identity,
    recorded_time,
    revision_numbers,
    written_number,
)
from sc_neurocore.studio.workspace_schema import (
    WORKSPACE_STATE_BLOCKS,
    WorkspaceSchemaError,
    head_revision,
    migrate_document,
    read_document,
    write_atomic,
)

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters to type checkers
    from sc_neurocore.studio.workspace_store import WorkspaceRevision, WorkspaceStore

TRASH_DIR = ".trash"
#: Persistent marker preventing a retained migration source from being re-adopted.
LEGACY_RETIRE_SUFFIX = ".legacy-retired"
#: Maximum length accepted for a single recovery token in ``.trash``.
MAX_TRASH_TOKEN_LENGTH = 256


def validate_trash_token(token: object) -> str:
    """Validate that a recovery token is a single non-hidden directory name.

    Parameters
    ----------
    token : object
        Candidate recovery token inside ``.trash``.

    Returns
    -------
    str
        Validated single-segment recovery token.

    Raises
    ------
    ValueError
        If ``token`` is empty, traverses parents, starts with a dot, or
        contains separators, drive colons, or control characters.
    """
    if (
        not isinstance(token, str)
        or not token
        or token != token.strip()
        or len(token) > MAX_TRASH_TOKEN_LENGTH
        or token.startswith(".")
        or "/" in token
        or "\\" in token
        or ":" in token
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in token)
    ):
        raise ValueError("Invalid recovery token")
    return token


def _trash_head(directory: Path) -> Mapping[str, Any]:
    """Return the head of a trashed workspace, or an empty one when it cannot be read."""
    head_path = directory / "head.json"
    empty: Mapping[str, Any] = {"state": {}}
    if not head_path.is_file() or head_path.is_symlink():
        return empty
    try:
        return read_document(head_path)
    except WorkspaceSchemaError:
        return empty


def _trash_entry_owner(head: Mapping[str, Any]) -> str:
    """Return the owner that the head of a trashed workspace records, or ``local``."""
    owner = head.get("owner")
    return owner if isinstance(owner, str) and owner else "local"


def _trash_revision(head: Mapping[str, Any]) -> int | None:
    """Return the current revision of a trashed workspace, or None when its head names none."""
    try:
        return head_revision(head)
    except WorkspaceSchemaError:
        return None


def _name_taken(workspace: Path) -> Exception:
    """Build the refusal of a restore without importing the store at module scope.

    The store imports these helpers, so binding its exception here at import
    time would close a cycle. The head of the live workspace is not read, because
    a damaged one takes the name as well, and so does one whose revisions cannot be
    listed: its revision is told as 0.
    """
    from sc_neurocore.studio.workspace_store import WorkspaceNameTaken

    try:
        stored = revision_numbers(workspace / "revisions")
    except OSError:
        stored = []
    return WorkspaceNameTaken(expected=None, actual=max(stored, default=0))


def _trash_owner_allowed(owner: str, *, actor: str | None, is_admin: bool) -> bool:
    """Apply the store's owner rule to a trashed workspace.

    The listing and the restore of the trash answer exactly as the live store does, so an
    unowned trash entry, like an unowned workspace, belongs to no principal.

    Parameters
    ----------
    owner : str
        The trashed workspace's recorded owner.
    actor : str | None
        The acting principal, or None for an internal call.
    is_admin : bool
        Whether the actor administers every workspace.

    Returns
    -------
    bool
        True when the actor may see or restore the entry.
    """
    from sc_neurocore.studio.workspace_store import _owner_allowed

    return _owner_allowed(owner, actor=actor, is_admin=is_admin)


def _access_denied() -> Exception:
    """Build an access-denied refusal without importing the store at module scope."""
    from sc_neurocore.studio.workspace_store import WorkspaceAccessDenied

    return WorkspaceAccessDenied("Project access denied")


def fork_workspace(
    store: WorkspaceStore,
    name: str,
    new_name: str,
    *,
    revision: int | None = None,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> WorkspaceRevision:
    """Copy one revision into a new workspace as its first revision.

    Parameters
    ----------
    store : WorkspaceStore
        Store holding the source workspace.
    name : str
        Workspace to copy from.
    new_name : str
        Name of the copy.
    revision : int | None, default=None
        Revision to copy; None copies the current one.
    owner : str, default="local"
        Owner recorded on the copy.
    actor : str | None, default=None
        Authenticated actor checked against the source workspace.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project to copy from; None takes whatever has the name now.

    Returns
    -------
    WorkspaceRevision
        The first revision of the copy.

    Notes
    -----
    A called function raises ``KeyError``: the source workspace or revision does not exist or is not
    accessible.

    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.

    A called function raises ``WorkspaceConflict``: the destination workspace already exists;
    forking never overwrites one.
    """
    document = store.load(
        name, revision=revision, actor=actor, is_admin=is_admin, project_id=project_id
    )
    return store.save(
        new_name,
        document["state"],
        expected_revision=None,
        owner=owner,
        actor=actor,
        is_admin=is_admin,
    )


def _branch_name(name: str, base_revision: int) -> str:
    """Name a branch after its source, which is cut where the whole would be too long."""
    origin = f" (from revision {base_revision})"
    while not name_fits(name + origin):
        name = name[:-1].rstrip()
    return name + origin


def branch_conflicting_edit(
    store: WorkspaceStore,
    name: str,
    state: Mapping[str, Any],
    *,
    base_revision: int,
    branch_name: str | None = None,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> WorkspaceRevision:
    """Keep an edit that lost a save conflict, instead of asking for it again.

    Parameters
    ----------
    store : WorkspaceStore
        Store holding the workspace whose save was refused.
    name : str
        Workspace the edit was made against.
    state : Mapping[str, Any]
        The refused Studio state, exactly as the editor had it.
    base_revision : int
        The revision the editor was working from.
    branch_name : str | None, default=None
        Name for the branch. Defaults to ``"<name> (from revision <n>)"``, with the end of a
        long name left out.
    owner : str, default="local"
        Owner recorded on the newly created branch workspace.
    actor : str | None, default=None
        Authenticated actor checked against the source workspace.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project the edit was made against; None takes whatever has the name now.

    Returns
    -------
    WorkspaceRevision
        The first revision of the branch.

    Notes
    -----
    A called function raises ``KeyError``: the source workspace or ``base_revision`` does not exist
    or is not accessible.

    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.

    A called function raises ``WorkspaceConflict``: a workspace of that name already exists;
    branching never overwrites one.
    """
    store.load(name, revision=base_revision, actor=actor, is_admin=is_admin, project_id=project_id)
    target = branch_name or _branch_name(name, base_revision)
    return store.save(
        target,
        state,
        expected_revision=None,
        owner=owner,
        actor=actor,
        is_admin=is_admin,
    )


def delete_workspace(
    store: WorkspaceStore,
    name: str,
    *,
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> Path:
    """Move a workspace aside so it can be restored.

    Validates the workspace name and checks existence before taking any lock so
    probes for nonexistent names never create lock files or retain registry
    entries.

    Parameters
    ----------
    store : WorkspaceStore
        Store holding the workspace.
    name : str
        Workspace to delete.
    actor : str | None, default=None
        Authenticated actor checked against the workspace's owner.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project that the caller means; None takes whatever has the name now.

    Returns
    -------
    Path
        Where the workspace now lives.

    Raises
    ------
    KeyError
        The workspace does not exist or is not accessible to ``actor``.

    Notes
    -----
    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.
    """
    lock_path(store.root, name)
    candidate_dir = store.workspace_dir(name)
    legacy_file = entry_path(store.root, f"{name}.json")
    if not candidate_dir.is_dir() and not legacy_file.is_file():
        raise KeyError(name)
    with store.lock(name):
        store.adopt_legacy(name)
        source = store.workspace_dir(name)
        if source.is_symlink() or not source.is_dir():
            raise KeyError(name)
        if not store.owner_allowed(name, actor=actor, is_admin=is_admin):
            raise KeyError(name)
        store.require_project(name, project_id)
        trash = store.root / TRASH_DIR
        trash.mkdir(parents=True, exist_ok=True)
        stamp = f"{name}.{int(store.now() * 1000)}-"
        # A long name leaves room for fewer digits; the time and the lock tell deletions apart.
        room = MAX_FILE_NAME_BYTES - len(os.fsencode(stamp))
        destination = entry_path(trash, f"{stamp}{uuid4().hex[:room]}")
        if legacy_file.is_file():
            write_atomic(
                entry_path(store.root / LOCK_DIR, f"{name}{LEGACY_RETIRE_SUFFIX}"), "retired\n"
            )
        source.rename(destination)
        return destination


def deleted_workspaces(
    store: WorkspaceStore,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> tuple[dict[str, object], ...]:
    """Return the workspaces waiting in the trash accessible to ``actor``, newest first.

    Parameters
    ----------
    store : WorkspaceStore
        Store whose trash is listed.
    actor : str | None, default=None
        Authenticated principal requesting the listing.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.

    Returns
    -------
    tuple[dict[str, object], ...]
        ``name``, ``token`` and ``deleted_at`` of each workspace, and what tells two of one
        name apart: ``project_id``, the current ``revision`` and its ``saved_at``. Each of
        these is None when the stored files do not say it.
    """
    trash = store.root / TRASH_DIR
    if not trash.is_dir():
        return ()
    entries: list[tuple[float, str, dict[str, object]]] = []
    for directory in trash.iterdir():
        if directory.is_symlink() or not directory.is_dir():
            continue
        head = _trash_head(directory)
        owner = _trash_entry_owner(head)
        if not _trash_owner_allowed(owner, actor=actor, is_admin=is_admin):
            continue
        name, _, stamp = directory.name.rpartition(".")
        milliseconds = written_number(stamp.partition("-")[0])
        deleted_at = None if milliseconds is None else milliseconds / 1000
        entries.append(
            (
                deleted_at or 0.0,
                directory.name,
                {
                    "deleted_at": deleted_at,
                    "name": name or directory.name,
                    "project_id": project_identity(directory / "revisions"),
                    "revision": _trash_revision(head),
                    "saved_at": recorded_time(head["state"]),
                    "token": directory.name,
                },
            )
        )
    return tuple(entry for *_, entry in sorted(entries, key=lambda row: row[:2], reverse=True))


def _remove_unused_directory(workspace: Path) -> None:
    """Free a name whose first save died after it made the directories and before any file.

    Nothing but an empty directory is removed: one that holds a file, a link or anything else
    keeps the name. The caller holds the workspace.
    """
    if workspace.is_symlink() or not workspace.is_dir():
        return
    revisions = workspace / "revisions"
    try:
        held = set(workspace.iterdir())
        if held == {revisions}:
            revisions.rmdir()
        if held <= {revisions}:
            workspace.rmdir()
    except OSError:
        return


def restore_workspace(
    store: WorkspaceStore,
    token: str,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> str:
    """Bring one deleted workspace back under its original name.

    Parameters
    ----------
    store : WorkspaceStore
        Store whose trash holds the workspace.
    token : str
        Recovery token that the listing of the trash gives.
    actor : str | None, default=None
        Authenticated actor checked against the owner of the deleted workspace.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.

    Returns
    -------
    str
        The name under which the workspace is live again.

    Raises
    ------
    KeyError
        No accessible deleted workspace carries that token.
    _name_taken
        If the name is used again by a workspace of the caller.
    _access_denied
        If a workspace of that name belongs to somebody else.

    Notes
    -----
    A called function raises ``ValueError``: the token is not a single non-hidden path segment.

    A called function raises ``WorkspaceNameTaken``: a live workspace already holds the name, also
    one that was saved before revisions existed and was not opened since. Restoring would overwrite
    or hide it, which is the loss this store exists to prevent. The empty directory of a save that
    died before it wrote a file does not hold the name.
    """
    clean_token = validate_trash_token(token)
    trash_root = (store.root / TRASH_DIR).resolve()
    source = entry_path(store.root / TRASH_DIR, clean_token)
    if source.is_symlink() or not source.is_dir() or source.resolve().parent != trash_root:
        raise KeyError(clean_token)
    name, _, _stamp = clean_token.rpartition(".")
    name = name or clean_token
    lock_path(store.root, name)
    trash_owner = _trash_entry_owner(_trash_head(source))
    if not _trash_owner_allowed(trash_owner, actor=actor, is_admin=is_admin):
        raise KeyError(clean_token)
    with store.lock(name):
        if source.is_symlink() or not source.is_dir():
            raise KeyError(clean_token)
        destination = store.workspace_dir(name)
        _remove_unused_directory(destination)
        if (
            destination.exists()
            or destination.is_symlink()
            or store.document_to_adopt(name) is not None
        ):
            if not store.owner_allowed(name, actor=actor, is_admin=is_admin):
                raise _access_denied()
            raise _name_taken(destination)
        shutil.move(str(source), str(destination))
        return name


def export_workspace(
    store: WorkspaceStore,
    name: str,
    *,
    revision: int | None = None,
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Return one revision as a self-contained document.

    Parameters
    ----------
    store : WorkspaceStore
        Store holding the workspace.
    name : str
        Workspace to export.
    revision : int | None, default=None
        Revision to export; None exports the current one.
    actor : str | None, default=None
        Authenticated actor checked against the workspace.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project to export; None takes whatever has the name now.

    Returns
    -------
    dict[str, Any]
        The stored document with the time of the export and the names of its state blocks.
        It is no project of this store, so it states no ``project_id``.

    Notes
    -----
    A called function raises ``KeyError``: the workspace or revision does not exist or is not
    accessible.

    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.
    """
    document = store.load(
        name, revision=revision, actor=actor, is_admin=is_admin, project_id=project_id
    )
    blocks = document.get("state") or {}
    return {
        **document,
        "exported_at": store.now(),
        "state_blocks_present": [block for block in WORKSPACE_STATE_BLOCKS if block in blocks],
    }


def import_workspace(
    store: WorkspaceStore,
    name: str,
    document: Mapping[str, Any],
    *,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
) -> WorkspaceRevision:
    """Create a workspace from an exported document.

    Notes
    -----
    A called function raises ``WorkspaceSchemaError``: the document is not a workspace this build
    reads.

    A called function raises ``WorkspaceConflict``: the destination already exists.
    """
    migrated = migrate_document(document)
    return store.save(
        name,
        migrated["state"],
        expected_revision=None,
        owner=owner,
        actor=actor,
        is_admin=is_admin,
    )


__all__ = [
    "MAX_TRASH_TOKEN_LENGTH",
    "TRASH_DIR",
    "delete_workspace",
    "deleted_workspaces",
    "export_workspace",
    "fork_workspace",
    "import_workspace",
    "restore_workspace",
    "validate_trash_token",
]
