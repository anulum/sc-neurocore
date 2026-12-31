# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio project owners and their assignment

"""Say who owns each stored project and give a project to an account.

A project belongs to the account that saved it first. A project of the local single-user
profile, or one that was stored before projects had owners, belongs to nobody: only an
administrator reaches it. Nothing that is stored tells who made it, so Studio never guesses.
An administrator names the account, and only ``head.json`` changes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.workspace_schema import (
    WorkspaceSchemaError,
    dump_canonical,
    read_document,
    write_atomic,
)
from sc_neurocore.studio.workspace_store import (
    HEAD_FILE,
    UNOWNED_OWNER,
    WorkspaceStore,
    recorded_owner,
)


class WorkspaceOwnerRefused(AuthoredRefusal):
    """Raised for an owner that no account can have."""


class WorkspaceOwnerChanged(ValueError):
    """Raised when a project does not belong to the account that the caller named.

    Parameters
    ----------
    owner : str | None
        The owner on record, or None when the project belongs to nobody.

    Attributes
    ----------
    owner : str | None
        The same owner.
    """

    owner: str | None

    def __init__(self, owner: str | None) -> None:
        super().__init__(
            "the project belongs to nobody. Nothing was changed: leave current_owner out."
            if owner is None
            else f"the project belongs to {owner!r}. Nothing was changed: name this account as "
            "current_owner to take the project from it."
        )
        self.owner = owner

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {"error": "project_owner_changed", "owner": self.owner, "reason": str(self)}


@dataclass(frozen=True, slots=True)
class WorkspaceOwner:
    """One stored project and the account that it belongs to.

    Attributes
    ----------
    name : str
        Project name.
    project_id : str | None
        What tells the project from another one that has its name later.
    owner : str | None
        Principal id of the owner, or None when the project belongs to nobody.
    """

    name: str
    project_id: str | None
    owner: str | None


@dataclass(frozen=True, slots=True)
class OwnerAssignment:
    """The result of giving a project to an account.

    Attributes
    ----------
    name : str
        Project name.
    owner : str
        The owner on record now.
    previous_owner : str | None
        The owner before the call, or None when the project belonged to nobody.
    changed : bool
        Whether the call wrote anything.
    """

    name: str
    owner: str
    previous_owner: str | None
    changed: bool


def _owner_of(head: Path) -> str | None:
    """Return the owner in a head, or None when it names none or cannot be read."""
    try:
        owner = recorded_owner(read_document(head))
    except WorkspaceSchemaError:
        return None
    return None if owner == UNOWNED_OWNER else owner


def workspace_owners(store: WorkspaceStore) -> tuple[WorkspaceOwner, ...]:
    """Return every stored project with its owner, by name.

    Parameters
    ----------
    store : WorkspaceStore
        Store being read. Nothing is written.

    Returns
    -------
    tuple[WorkspaceOwner, ...]
        One entry for each listed project. A project that lost its head belongs to nobody.
    """
    return tuple(
        WorkspaceOwner(
            name=str(entry["name"]),
            project_id=None if entry["project_id"] is None else str(entry["project_id"]),
            owner=_owner_of(store.workspace_dir(str(entry["name"])) / HEAD_FILE),
        )
        for entry in store.list_workspaces()
    )


def assign_workspace_owner(
    store: WorkspaceStore,
    name: str,
    owner: str,
    *,
    current_owner: str | None = None,
    project_id: str | None = None,
    before_write: Callable[[str | None], None] | None = None,
) -> OwnerAssignment:
    """Record another owner for one project and change nothing else.

    The revisions, the comments and the attached recordings stay as they are. The head is
    replaced in one step, so an interrupted call leaves the old owner or the new one, and the
    same call can be repeated.

    Parameters
    ----------
    store : WorkspaceStore
        Store holding the project.
    name : str
        Project name.
    owner : str
        Principal id of the new owner. The caller has checked that the account exists.
    current_owner : str | None, default=None
        The owner that the caller believes the project has. None means that it belongs to nobody.
    project_id : str | None, default=None
        The project that the caller was shown. None accepts whatever has the name.
    before_write : Callable[[str | None], None] | None, default=None
        Called with the previous owner right before the head is replaced, while the project is
        held. An error it raises leaves the project unchanged.

    Returns
    -------
    OwnerAssignment
        The owner before and after. Nothing is written when ``owner`` is on record already.

    Raises
    ------
    WorkspaceOwnerRefused
        If ``owner`` is empty or the reserved word for a project without an owner.
    WorkspaceOwnerChanged
        If the project belongs to an account other than ``current_owner``.
    KeyError
        If there is no such project, or its head is lost.

    Notes
    -----
    A damaged head raises :class:`~sc_neurocore.studio.workspace_schema.WorkspaceSchemaError`, and
    a name that does not hold the project ``project_id`` raises
    :class:`~sc_neurocore.studio.workspace_store.WorkspaceReplaced`.
    """
    if not owner.strip() or owner.strip().casefold() == UNOWNED_OWNER:
        raise WorkspaceOwnerRefused("a project owner is the principal id of an account.")
    if not store.exists(name):
        raise KeyError(name)
    with store.lock(name):
        store.require_project(name, project_id)
        path = store.workspace_dir(name) / HEAD_FILE
        head = read_document(path)
        recorded = recorded_owner(head)
        previous = None if recorded == UNOWNED_OWNER else recorded
        if previous == owner:
            return OwnerAssignment(name, owner, previous, changed=False)
        if previous != current_owner:
            raise WorkspaceOwnerChanged(previous)
        if before_write is not None:
            before_write(previous)
        write_atomic(path, dump_canonical({**head, "owner": owner}) + "\n")
    return OwnerAssignment(name, owner, previous, changed=True)


__all__ = [
    "OwnerAssignment",
    "WorkspaceOwner",
    "WorkspaceOwnerChanged",
    "WorkspaceOwnerRefused",
    "assign_workspace_owner",
    "workspace_owners",
]
