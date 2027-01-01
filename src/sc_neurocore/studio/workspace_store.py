# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio versioned workspace store

"""Saving a workspace adds a revision; it never overwrites one.

Three failures this replaces, each reproduced through the old public API
before it was written:

* **Lost update.** Two editors loaded the same workspace and both saved; the
  second save silently replaced the first, with nothing to notice it by. A
  save now states the revision it was made from, and a save from a stale
  revision is refused as a conflict instead of winning.
* **Unrecoverable delete.** ``delete_project`` called ``os.remove``. Deletion
  now moves the workspace aside, where it can be restored or purged
  deliberately.
* **Torn file.** A save truncated the live file and wrote into it. Under a
  real ``RLIMIT_FSIZE`` refusal a 156-byte workspace became 65,536 bytes of
  unterminated JSON and loading it raised — the previous revision was gone.
  Revisions are written to a sibling temporary file and moved into place.
* **Lost update again, through the gap in the check.** Refusing a stale save
  is only a refusal if reading the head and writing the next revision happen
  together. They did not: two savers read the same head, both believed they
  were creating revision 1, both were acknowledged, and one payload was
  overwritten. Every operation that writes or moves a workspace now holds that
  workspace against other threads and other processes for as long as it needs
  it — see :mod:`sc_neurocore.studio.workspace_lock` — and a revision number
  is never reused even if a previous writer died between its two writes. Only
  the listing holds nothing; :mod:`sc_neurocore.studio.workspace_listing` says why.

A workspace directory holds ``revisions/<n>.json`` (immutable), ``head.json``
(which revision is current) and ``trash/`` (deleted workspaces). Forking copies
a revision into a new workspace, so a user can branch without touching the one
they branched from.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sc_neurocore.studio.workspace_lifecycle import (
    LEGACY_RETIRE_SUFFIX,
    branch_conflicting_edit,
    delete_workspace,
    deleted_workspaces,
    export_workspace,
    fork_workspace,
    import_workspace,
    restore_workspace,
)
from sc_neurocore.studio.workspace_lock import (
    DEFAULT_LOCK_TIMEOUT,
    LOCK_DIR,
    entry_path,
    lock_path,
    workspace_lock,
)
from sc_neurocore.studio.workspace_portability import require_portable
from sc_neurocore.studio.workspace_records import (
    project_identity,
    read_revision,
    readable_revisions,
    recorded_time,
    revision_numbers,
)
from sc_neurocore.studio.workspace_schema import (
    PROJECT_PAYLOAD_VERSION,
    SCHEMA_VERSION,
    WORKSPACE_SCHEMA_VERSION,
    WorkspaceSchemaError,
    dump_canonical,
    head_revision,
    read_document,
    write_atomic,
)

REVISIONS_DIR = "revisions"
#: Suffix of the pre-revision one-file-per-workspace layout.
LEGACY_SUFFIX = ".json"
TRASH_DIR = ".trash"
HEAD_FILE = "head.json"


class WorkspaceAccessDenied(PermissionError):
    """Raised when a non-admin caller attempts to modify another user's workspace."""


class WorkspaceConflict(ValueError):
    """Raised when a save is made from a revision that is not the current one.

    Parameters
    ----------
    expected : int | None
        Revision that the save started from.
    actual : int
        The present revision.

    Attributes
    ----------
    expected : int or None
        The revision the caller believed was current; None when the workspace should be new.
    actual : int
        The revision that is current; 0 when there is no workspace of this name.
    code : str, default="workspace_conflict"
        The error code of the public detail.
    """

    code: str = "workspace_conflict"

    def __init__(self, *, expected: int | None, actual: int) -> None:
        super().__init__(self._reason(expected, actual))
        self.expected = expected
        self.actual = actual

    @staticmethod
    def _reason(expected: int | None, actual: int) -> str:
        """Return the sentence for the caller, who asked for a new workspace or a known one."""
        if expected is None:
            return (
                f"a project with this name exists already, at revision {actual}. Nothing was "
                "changed. Use another name, or open that project and go on from there."
            )
        if not actual:
            return (
                f"no project has this name, so nothing was saved on its revision {expected}. "
                "Save the work as a new project."
            )
        return (
            f"the workspace moved to revision {actual} while you were editing revision "
            f"{expected}; reload and reapply your change."
        )

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "actual_revision": self.actual,
            "error": self.code,
            "expected_revision": self.expected,
            "reason": str(self),
        }


class WorkspaceNameTaken(WorkspaceConflict):
    """Raised when a deleted workspace cannot come back because its name is in use.

    Attributes
    ----------
    code : str, default="workspace_name_taken"
        The error code of the public detail.
    """

    code: str = "workspace_name_taken"

    @staticmethod
    def _reason(expected: int | None, actual: int) -> str:
        """Return the sentence for the caller, which needs neither number."""
        return (
            "the name of the deleted project is in use. Nothing was changed: the deleted project "
            "stays in the trash, and what has the name stays as it is. To restore the deleted "
            "project, first delete the project that has its name now; that one can be restored "
            "later, too."
        )


class WorkspaceRecoveryNeeded(ValueError):
    """Raised when revisions are stored but nothing records which of them is current.

    That is how a workspace looks when its head is lost, for example after a backup was
    restored in part. No revision is chosen for the caller and nothing is written.

    Parameters
    ----------
    revisions : Sequence[int]
        Numbers of the stored revisions, lowest first. Each can be opened by its number.

    Attributes
    ----------
    revisions : tuple[int, ...]
        The same numbers.
    """

    revisions: tuple[int, ...]

    def __init__(self, revisions: Sequence[int]) -> None:
        super().__init__(
            f"the workspace holds stored revisions ({len(revisions)}) but no record of which "
            "one is current; open a revision by its number and save it under another name. "
            "Nothing was changed."
        )
        self.revisions = tuple(revisions)

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "workspace_recovery_needed",
            "reason": str(self),
            "revisions": list(self.revisions),
        }


class WorkspaceReplaced(ValueError):
    """Raised when a name no longer holds the project that the caller opened.

    A project can be deleted and another one saved under its name. Both begin at revision 1,
    so the revision number alone does not tell them apart.
    """

    def __init__(self) -> None:
        super().__init__(
            "this name no longer holds the project that was opened; save the work under "
            "another name, or open the project again. Nothing was changed."
        )

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {"error": "workspace_replaced", "reason": str(self)}


@dataclass(frozen=True, slots=True)
class WorkspaceRevision:
    """One immutable saved revision of a workspace.

    Attributes
    ----------
    name : str
        Workspace name.
    revision : int
        Monotonic revision number, starting at 1.
    saved_at : float | None
        Unix timestamp the revision was written, or None when the stored file records no
        usable time. A save always records one.
    state_sha256 : str | None
        Digest of the canonical state JSON, or None when the state cannot be opened
        unchanged. The history keeps the revision in either case.
    parent : int | None
        The revision this one was saved from.
    project_id : str | None, default=None
        What tells the workspace from another one that has its name later; see
        :func:`~sc_neurocore.studio.workspace_records.project_identity`.
    """

    name: str
    revision: int
    saved_at: float | None
    state_sha256: str | None
    parent: int | None
    project_id: str | None = None

    def to_public_dict(self) -> dict[str, object]:
        """Return a path-free JSON representation of this revision."""
        return {
            "name": self.name,
            "parent": self.parent,
            "project_id": self.project_id,
            "revision": self.revision,
            "saved_at": self.saved_at,
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "state_sha256": self.state_sha256,
        }


#: The owner recorded for a workspace that names none: data saved before owner ACLs, or by the
#: local single-user profile. It belongs to no principal.
UNOWNED_OWNER = "local"


def _owner_allowed(owner: str, *, actor: str | None, is_admin: bool) -> bool:
    """Return whether ``actor`` may access a workspace owned by ``owner``.

    A workspace without a recorded owner reads as :data:`UNOWNED_OWNER` and belongs to no
    principal: only an administrator, or a call that names no actor, reaches it. Ownership
    is never inferred from an actor's name, so a principal called ``local`` gains nothing.

    Parameters
    ----------
    owner : str
        The workspace's recorded owner, or :data:`UNOWNED_OWNER`.
    actor : str | None
        The acting principal, or None for an internal call.
    is_admin : bool
        Whether the actor administers every workspace.

    Returns
    -------
    bool
        True when the actor may read and change the workspace.
    """
    if is_admin or actor is None:
        return True
    return owner != UNOWNED_OWNER and owner == actor


def state_digest(state: Mapping[str, Any]) -> str:
    """Return the digest of one workspace state's canonical JSON."""
    return hashlib.sha256(dump_canonical(dict(state)).encode("utf-8")).hexdigest()


def _stored_state_digest(state: Mapping[str, Any]) -> str | None:
    """Return the digest of a stored state only if Studio can open it unchanged.

    Parameters
    ----------
    state : Mapping[str, Any]
        The state of a revision as it was read.

    Returns
    -------
    str | None
        The digest, or None for a non-portable state.
    """
    try:
        # Count the revision level before indentation adds space at every level of the state.
        require_portable({"state": state})
        return state_digest(state)
    except ValueError:
        return None


def recorded_owner(head: Mapping[str, Any]) -> str:
    """Return the owner that a workspace head records.

    Parameters
    ----------
    head : Mapping[str, Any]
        The parsed head document.

    Returns
    -------
    str
        The recorded owner, or :data:`UNOWNED_OWNER` when the head names none.
    """
    owner = head.get("owner")
    return owner if isinstance(owner, str) and owner else UNOWNED_OWNER


class WorkspaceStore:
    """A directory of workspaces, each an append-only list of revisions.

    Parameters
    ----------
    root : Path
        Directory holding one subdirectory per workspace.
    clock : Any, default=None
        Returns the current Unix timestamp; defaults to :func:`time.time`.
    lock_timeout : float, default=DEFAULT_LOCK_TIMEOUT
        How long an operation waits for another writer of the same workspace
        before being refused with
        :class:`~sc_neurocore.studio.workspace_lock.WorkspaceLockTimeout`.
    """

    def __init__(
        self,
        *,
        root: Path,
        clock: Any = None,
        lock_timeout: float = DEFAULT_LOCK_TIMEOUT,
    ) -> None:
        self._root = root
        self._clock = clock or time.time
        self._lock_timeout = lock_timeout
        self._root.mkdir(parents=True, exist_ok=True)

    def lock(self, name: str) -> AbstractContextManager[None]:
        """Hold one workspace against every other writer, in this process and others.

        Every method here that writes, and every read that a writer depends
        on, runs inside this. It is re-entrant within one thread, so a locked
        operation may call another one; a different thread or process waits.
        """
        return workspace_lock(self._root, name, timeout=self._lock_timeout)

    @property
    def root(self) -> Path:
        """Return the directory this store keeps workspaces in."""
        return self._root

    def workspace_dir(self, name: str) -> Path:
        """Return the directory holding one workspace's revisions and head."""
        return entry_path(self._root, name)

    def now(self) -> float:
        """Return this store's clock, so collaborators stamp the same time."""
        return float(self._clock())

    def _revision_path(self, name: str, revision: int) -> Path:
        return entry_path(self.workspace_dir(name) / REVISIONS_DIR, f"{revision}.json")

    def _head_path(self, name: str) -> Path:
        return self.workspace_dir(name) / HEAD_FILE

    def _legacy_path(self, name: str) -> Path:
        """Return where the pre-revision store kept this workspace."""
        return entry_path(self._root, f"{name}{LEGACY_SUFFIX}")

    def adopt_legacy(self, name: str) -> bool:
        """Bring a pre-revision workspace file into the revision layout.

        Before revisions, a workspace was one flat ``<name>.json`` in the
        project root. Those files are invisible to a store that reads
        ``<name>/head.json``, so an existing installation would have found its
        saved work simply gone. The flat file becomes revision 1 and is left
        on disk untouched: an adoption that writes is reversible by deleting
        the directory, one that deleted would not be.

        A file that is not a readable workspace is skipped, not adopted and
        not raised over: it stays on disk and the name behaves as unused. Neither
        is a file beside revisions of its own name that no head names: it is not
        known to be their first one, so nothing there is written over.

        Parameters
        ----------
        name : str
            Name of the workspace.

        Returns
        -------
        bool
            Whether an adoption happened. Adopting twice is a no-op, because
            the second call finds a head.
        """
        with self.lock(name):
            return self._adopt_legacy_held(name)

    def document_to_adopt(self, name: str) -> dict[str, Any] | None:
        """Return the pre-revision file that opening a workspace adopts.

        Parameters
        ----------
        name : str
            Workspace name.

        Returns
        -------
        dict[str, Any] | None
            The document, or None when there is none to adopt: no such file can be read, a
            head replaced it, a deletion retired it, or other revisions are stored.
        """
        document = self._flat_document(name)
        if document is None or self._adoption(name, document) is None:
            return None
        return document

    def _flat_document(self, name: str) -> dict[str, Any] | None:
        """Read the pre-revision file of a workspace without a head.

        Parameters
        ----------
        name : str
            Workspace name.

        Returns
        -------
        dict[str, Any] | None
            The document, or None when a head replaced the file, a deletion retired it, or
            there is no file that can be read as a workspace.
        """
        if entry_path(self._root / LOCK_DIR, f"{name}{LEGACY_RETIRE_SUFFIX}").exists():
            return None
        if self._head_path(name).is_file() or not self._legacy_path(name).is_file():
            return None
        try:
            return read_document(self._legacy_path(name))
        except WorkspaceSchemaError:
            # A file in the project root that is not a readable workspace is
            # left exactly where it is and adopted by nobody.
            return None

    def _adoption(self, name: str, document: Mapping[str, Any]) -> dict[str, Any] | None:
        """Return the revision 1 that adopting a pre-revision file leaves behind.

        Parameters
        ----------
        name : str
            Workspace name.
        document : Mapping[str, Any]
            The contents of the flat file.

        Returns
        -------
        dict[str, Any] | None
            The revision made of the file, or the stored one when an earlier adoption of the
            same file ended before it wrote the head. None when anything else is stored: a
            revision that is not known to come from this file is never written over.
        """
        recorded = recorded_time(document)
        revision = {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "schema_number": SCHEMA_VERSION,
            "name": name,
            "revision": 1,
            "parent": None,
            "saved_at": float(self._clock()) if recorded is None else recorded,
            "version": document.get("version") or PROJECT_PAYLOAD_VERSION,
            "adopted_from": "studio.project-save.v0",
            "state": dict(document["state"]),
        }
        numbers = self._stored_numbers(name)
        if not numbers:
            return revision
        if numbers != [1]:
            return None
        try:
            stored = read_document(self._revision_path(name, 1))
            if recorded is None:
                revision["saved_at"] = recorded_time(stored)
            require_portable(stored)
            require_portable(revision)
            # The texts are compared because Python takes 1, 1.0 and True for equal.
            same = dump_canonical(stored) == dump_canonical(revision)
        except ValueError:
            return None
        return stored if same else None

    def _adopt_legacy_held(self, name: str) -> bool:
        """Adopt a legacy file with this workspace already held."""
        document = self._flat_document(name)
        revision = None if document is None else self._adoption(name, document)
        if revision is None:
            return False
        if not self._stored_numbers(name):
            require_portable(revision)
            (self.workspace_dir(name) / REVISIONS_DIR).mkdir(parents=True, exist_ok=True)
            write_atomic(self._revision_path(name, 1), dump_canonical(revision) + "\n")
        write_atomic(
            self._head_path(name),
            dump_canonical(
                {
                    "schema_version": WORKSPACE_SCHEMA_VERSION,
                    "schema_number": SCHEMA_VERSION,
                    "name": name,
                    "owner": "local",
                    "state": {"revision": 1, "saved_at": revision["saved_at"]},
                }
            )
            + "\n",
        )
        return True

    def _may_exist_unlocked(self, name: str) -> bool:
        """Return whether a workspace directory or legacy file exists without locking."""
        lock_path(self._root, name)
        return self.workspace_dir(name).is_dir() or self._legacy_path(name).is_file()

    def _head_owner_held(self, name: str) -> str:
        """Return the persisted workspace owner while the workspace lock is held."""
        path = self._head_path(name)
        if not path.is_file():
            return "local"
        try:
            document = read_document(path)
        except WorkspaceSchemaError:
            return "local"
        return recorded_owner(document)

    def owner_allowed(
        self,
        name: str,
        *,
        actor: str | None = None,
        is_admin: bool = True,
    ) -> bool:
        """Return whether ``actor`` is authorised to access workspace ``name``."""
        if is_admin or actor is None:
            return True
        if not self._may_exist_unlocked(name):
            return False
        with self.lock(name):
            self._adopt_legacy_held(name)
            if not self._head_path(name).is_file():
                return False
            return _owner_allowed(self._head_owner_held(name), actor=actor, is_admin=is_admin)

    def exists(self, name: str) -> bool:
        """Return whether a workspace has at least one revision."""
        if not self._may_exist_unlocked(name):
            return False
        with self.lock(name):
            self._adopt_legacy_held(name)
            return self._head_path(name).is_file()

    def head_revision(self, name: str) -> int | None:
        """Return the current revision number, or ``None`` for a new workspace."""
        if not self._may_exist_unlocked(name):
            return None
        with self.lock(name):
            return self._head_revision_held(name)

    def project_id(self, name: str) -> str | None:
        """Return what tells the project from another one that has its name later.

        Parameters
        ----------
        name : str
            Workspace name.

        Returns
        -------
        str | None
            The digest of the oldest stored revision, or None when none can be read.
        """
        lock_path(self._root, name)
        return project_identity(self.workspace_dir(name) / REVISIONS_DIR)

    def require_project(self, name: str, project_id: str | None) -> None:
        """Refuse a request that was meant for another project of the same name.

        The caller holds the workspace, so that the project cannot be replaced between this
        check and what is done to it.

        Parameters
        ----------
        name : str
            Workspace name.
        project_id : str | None
            The project that the caller opened, or None when the caller does not say.

        Raises
        ------
        WorkspaceReplaced
            The name does not hold that project.
        """
        if project_id is not None and project_id != self.project_id(name):
            raise WorkspaceReplaced

    def _head_revision_held(self, name: str) -> int | None:
        """Read a positive revision number with this workspace already held.

        A workspace without a head is new, also when a first save died before it wrote one.
        With a pre-revision file beside revisions that did not come from it, it is not.
        """
        self._adopt_legacy_held(name)
        path = self._head_path(name)
        if path.is_file():
            try:
                return head_revision(read_document(path))
            except WorkspaceSchemaError as exc:
                raise WorkspaceSchemaError(
                    f"the record of the current revision cannot be read: {exc}. A revision can "
                    "still be opened by its number"
                ) from exc
        if self._flat_document(name) is not None:
            raise WorkspaceRecoveryNeeded(self._stored_numbers(name))
        return None

    def _holds_work_without_an_owner(self, name: str) -> bool:
        """Tell whether a workspace lost its head, which recorded the owner, but not its work.

        An empty directory of revisions, as a save leaves it that died early, holds none.
        """
        directory = self.workspace_dir(name)
        if self._head_path(name).is_file() or not directory.is_dir():
            return False
        return bool(self._stored_numbers(name)) or any(
            entry.name != REVISIONS_DIR for entry in directory.iterdir()
        )

    def _stored_numbers(self, name: str) -> list[int]:
        """Return the numbers of the stored revisions, lowest first."""
        directory = self.workspace_dir(name) / REVISIONS_DIR
        return revision_numbers(directory) if directory.is_dir() else []

    def _highest_revision(self, name: str) -> int:
        """Return the largest revision number on disk, or zero.

        A writer that died between writing its revision and writing the head
        leaves a revision file the head does not point at. Numbering from the
        head alone would hand that number to the next save, which would then
        overwrite a stored state. Numbering from whichever is higher never
        reuses a number, so no stored revision is ever written over.
        """
        return max(self._stored_numbers(name), default=0)

    def save(
        self,
        name: str,
        state: Mapping[str, Any],
        *,
        expected_revision: int | None = None,
        owner: str = "local",
        actor: str | None = None,
        is_admin: bool = True,
        project_id: str | None = None,
    ) -> WorkspaceRevision:
        """Append one revision, refusing a save made from a stale one.

        Parameters
        ----------
        name : str
            Workspace name, already validated by the caller.
        state : Mapping[str, Any]
            Complete Studio state to persist.
        expected_revision : int | None, default=None
            The revision the caller edited. ``None`` means "this workspace is
            new"; saving with ``None`` over an existing workspace is a
            conflict, because the caller did not know it was there.
        owner : str, default="local"
            Owner recorded when creating a new workspace.
        actor : str | None, default=None
            Authenticated actor checked against an existing workspace's owner.
        is_admin : bool, default=True
            Whether the caller holds administrative privilege.
        project_id : str | None, default=None
            The project that the caller edited, as its load or last save reported it. None
            compares the revision number alone.

        Returns
        -------
        WorkspaceRevision
            The revision that was written.

        Notes
        -----
        A called function raises ``WorkspaceAccessDenied``: a non-admin attempted to write to a
        workspace owned by another actor, or to one that lost the record of its owner.

        A called function raises ``WorkspaceReplaced``: the name does not hold the project
        ``project_id`` any more.

        A called function raises ``WorkspaceConflict``: the workspace has moved on since
        ``expected_revision``.

        A called function raises ``WorkspaceRecoveryNeeded``: revisions are stored beside a
        pre-revision file, and no head names one.
        """
        with self.lock(name):
            return self._save_held(
                name,
                state,
                expected_revision=expected_revision,
                owner=owner,
                actor=actor,
                is_admin=is_admin,
                project_id=project_id,
            )

    def _save_held(
        self,
        name: str,
        state: Mapping[str, Any],
        *,
        expected_revision: int | None,
        owner: str = "local",
        actor: str | None = None,
        is_admin: bool = True,
        project_id: str | None = None,
    ) -> WorkspaceRevision:
        """Append one revision with this workspace already held."""
        self._adopt_legacy_held(name)
        if self._holds_work_without_an_owner(name) and not _owner_allowed(
            UNOWNED_OWNER, actor=actor, is_admin=is_admin
        ):
            raise WorkspaceAccessDenied("Project access denied")
        current = self._head_revision_held(name)
        if current is not None:
            persisted_owner = self._head_owner_held(name)
            if not _owner_allowed(persisted_owner, actor=actor, is_admin=is_admin):
                raise WorkspaceAccessDenied("Project access denied")
        else:
            persisted_owner = owner
        self.require_project(name, project_id)
        if current != expected_revision:
            raise WorkspaceConflict(expected=expected_revision, actual=current or 0)
        revision = max(current or 0, self._highest_revision(name)) + 1
        saved_at = float(self._clock())
        document = {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "schema_number": SCHEMA_VERSION,
            "name": name,
            "revision": revision,
            "parent": current,
            "saved_at": saved_at,
            # A revision is also a project payload: the evidence bundle
            # contract reads name, saved_at, version and state from it.
            "version": PROJECT_PAYLOAD_VERSION,
            "state": dict(state),
        }
        require_portable(document)
        directory = self.workspace_dir(name) / REVISIONS_DIR
        directory.mkdir(parents=True, exist_ok=True)
        write_atomic(self._revision_path(name, revision), dump_canonical(document) + "\n")
        head = {
            "schema_version": WORKSPACE_SCHEMA_VERSION,
            "schema_number": SCHEMA_VERSION,
            "name": name,
            "owner": persisted_owner,
            "state": {"revision": revision, "saved_at": saved_at},
        }
        write_atomic(self._head_path(name), dump_canonical(head) + "\n")
        return WorkspaceRevision(
            name=name,
            revision=revision,
            saved_at=saved_at,
            state_sha256=state_digest(state),
            parent=current,
            project_id=project_id or self.project_id(name),
        )

    def load(
        self,
        name: str,
        *,
        revision: int | None = None,
        actor: str | None = None,
        is_admin: bool = True,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Return one revision's document, defaulting to the current one.

        See :meth:`load_project`, which also says which project it belongs to.

        Notes
        -----
        A called function raises ``KeyError``: the workspace or the requested revision does not
        exist or is not accessible to ``actor``.

        A called function raises ``WorkspaceReplaced``: the name does not hold the project
        ``project_id`` any more.

        A called function raises ``WorkspaceSchemaError``: the stored revision cannot be read as a
        workspace.

        A called function raises ``WorkspaceRecoveryNeeded``: no revision was named, and revisions
        are stored without a head.
        """
        document, _ = self.load_project(
            name, revision=revision, actor=actor, is_admin=is_admin, project_id=project_id
        )
        return document

    def load_project(
        self,
        name: str,
        *,
        revision: int | None = None,
        actor: str | None = None,
        is_admin: bool = True,
        project_id: str | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        """Return one revision and the project that it belongs to.

        Both are read while the workspace is held, so they belong together.

        Parameters
        ----------
        name : str
            Workspace name.
        revision : int | None, default=None
            Number of the revision; None reads the current one.
        actor : str | None, default=None
            Authenticated actor checked against the workspace's owner.
        is_admin : bool, default=True
            Whether the caller holds administrative privilege.
        project_id : str | None, default=None
            The project that the caller means; None takes whatever has the name now.

        Returns
        -------
        tuple[dict[str, Any], str | None]
            The stored document and the ``project_id`` to state with a later write.

        Raises
        ------
        KeyError
            The workspace or the requested revision does not exist or is not
            accessible to ``actor``.
        WorkspaceRecoveryNeeded
            No revision was named, and revisions are stored without a head.

        Notes
        -----
        A called function raises ``WorkspaceReplaced``: the name does not hold the project
        ``project_id`` any more.

        A called function raises ``WorkspaceSchemaError``: the stored revision cannot be read as a
        workspace.
        """
        if not self._may_exist_unlocked(name):
            raise KeyError(name)
        with self.lock(name):
            self._adopt_legacy_held(name)
            if not _owner_allowed(self._head_owner_held(name), actor=actor, is_admin=is_admin):
                raise KeyError(name)
            self.require_project(name, project_id)
            target = self._head_revision_held(name) if revision is None else revision
            if target is not None:
                return self._read_revision(name, target), self.project_id(name)
            stored = self._stored_numbers(name)
            if stored:
                raise WorkspaceRecoveryNeeded(stored)
            raise KeyError(name)

    def _read_revision(self, name: str, target: int) -> dict[str, Any]:
        """Return one stored revision, with an unusable save time reported as none."""
        path = self._revision_path(name, target)
        if target < 1 or not path.is_file():
            raise KeyError(f"{name}@{target}")
        try:
            document = read_revision(path, name, target)
        except WorkspaceSchemaError as exc:
            raise WorkspaceSchemaError(f"revision {target} cannot be opened: {exc}") from exc
        if recorded_time(document) is None:
            document["saved_at"] = None
        require_portable(document)
        return document

    def revisions(
        self,
        name: str,
        *,
        actor: str | None = None,
        is_admin: bool = True,
    ) -> tuple[WorkspaceRevision, ...]:
        """Return every stored revision of one workspace, oldest first."""
        if not self._may_exist_unlocked(name):
            if not is_admin and actor is not None:
                raise KeyError(name)
            return ()
        with self.lock(name):
            self._adopt_legacy_held(name)
            if not _owner_allowed(self._head_owner_held(name), actor=actor, is_admin=is_admin):
                raise KeyError(name)
            return self._revisions_held(name)

    def _revisions_held(self, name: str) -> tuple[WorkspaceRevision, ...]:
        """Return every stored revision with this workspace already held."""
        project_id = self.project_id(name)
        return tuple(
            WorkspaceRevision(
                name=name,
                revision=number,
                saved_at=recorded_time(document),
                state_sha256=_stored_state_digest(document["state"]),
                parent=document.get("parent"),
                project_id=project_id,
            )
            for number, document in readable_revisions(
                self.workspace_dir(name) / REVISIONS_DIR, name
            )
        )

    def list_workspaces(
        self,
        *,
        actor: str | None = None,
        is_admin: bool = True,
    ) -> tuple[dict[str, object], ...]:
        """Return one summary per workspace accessible to ``actor``; see ``workspace_listing``."""
        # The listing is written against this class, so it is imported when it is needed.
        from sc_neurocore.studio.workspace_listing import list_stored_workspaces

        return list_stored_workspaces(self, actor=actor, is_admin=is_admin)

    def fork(
        self,
        name: str,
        new_name: str,
        *,
        revision: int | None = None,
        owner: str = "local",
        actor: str | None = None,
        is_admin: bool = True,
        project_id: str | None = None,
    ) -> WorkspaceRevision:
        """Copy one revision into a new workspace; see ``workspace_lifecycle``."""
        return fork_workspace(
            self,
            name,
            new_name,
            revision=revision,
            owner=owner,
            actor=actor,
            is_admin=is_admin,
            project_id=project_id,
        )

    def branch_conflicting_edit(
        self,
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
        """Keep an edit refused by a save conflict; see ``workspace_lifecycle``."""
        return branch_conflicting_edit(
            self,
            name,
            state,
            base_revision=base_revision,
            branch_name=branch_name,
            owner=owner,
            actor=actor,
            is_admin=is_admin,
            project_id=project_id,
        )

    def delete(
        self,
        name: str,
        *,
        actor: str | None = None,
        is_admin: bool = True,
        project_id: str | None = None,
    ) -> Path:
        """Move a workspace aside so it can be restored."""
        return delete_workspace(self, name, actor=actor, is_admin=is_admin, project_id=project_id)

    def deleted(
        self,
        *,
        actor: str | None = None,
        is_admin: bool = True,
    ) -> tuple[dict[str, object], ...]:
        """Return the workspaces waiting in the trash, newest first."""
        return deleted_workspaces(self, actor=actor, is_admin=is_admin)

    def restore(
        self,
        token: str,
        *,
        actor: str | None = None,
        is_admin: bool = True,
    ) -> str:
        """Bring one deleted workspace back under its original name."""
        return restore_workspace(self, token, actor=actor, is_admin=is_admin)

    def export_document(
        self,
        name: str,
        *,
        revision: int | None = None,
        actor: str | None = None,
        is_admin: bool = True,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Return one revision as a self-contained document; see ``workspace_lifecycle``."""
        return export_workspace(
            self,
            name,
            revision=revision,
            actor=actor,
            is_admin=is_admin,
            project_id=project_id,
        )

    def import_document(
        self,
        name: str,
        document: Mapping[str, Any],
        *,
        owner: str = "local",
        actor: str | None = None,
        is_admin: bool = True,
    ) -> WorkspaceRevision:
        """Create a workspace from an exported document."""
        return import_workspace(
            self,
            name,
            document,
            owner=owner,
            actor=actor,
            is_admin=is_admin,
        )


__all__ = [
    "HEAD_FILE",
    "LEGACY_SUFFIX",
    "REVISIONS_DIR",
    "TRASH_DIR",
    "WorkspaceAccessDenied",
    "WorkspaceConflict",
    "WorkspaceNameTaken",
    "WorkspaceReplaced",
    "WorkspaceRevision",
    "WorkspaceStore",
    "recorded_owner",
    "state_digest",
]
