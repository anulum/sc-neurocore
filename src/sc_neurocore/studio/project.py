# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio project persistence

"""Studio project storage.

Projects are saved, listed, loaded, revised, commented, forked, deleted,
restored, exported and imported here. The graph-to-target pipeline lives in
:mod:`sc_neurocore.studio.project_pipeline`; its public names are re-exported
here, as the same objects, so historical imports keep working.
"""

from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Callable, Mapping
from typing import Any, cast

from sc_neurocore.hdl_gen import sanitize_ident
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.project_manifest import build_project_save_manifest
from sc_neurocore.studio.project_paths import resolve_studio_project_root
from sc_neurocore.studio.project_pipeline import (
    PIPELINE_COSIM_STEP_LIMIT as PIPELINE_COSIM_STEP_LIMIT,
    PIPELINE_Q_FORMATS as PIPELINE_Q_FORMATS,
    PIPELINE_ROUTE as PIPELINE_ROUTE,
    run_pipeline as run_pipeline,
)
from sc_neurocore.studio.workspace_lifecycle import validate_trash_token
from sc_neurocore.studio.workspace_lock import (
    DEFAULT_LOCK_TIMEOUT,
    MAX_WORKSPACE_NAME_BYTES,
    MAX_WORKSPACE_NAME_LENGTH,
    name_fits,
)
from sc_neurocore.studio.workspace_ownership import (
    OwnerAssignment,
    WorkspaceOwner,
    assign_workspace_owner,
    workspace_owners,
)
from sc_neurocore.studio.workspace_portability import require_portable
from sc_neurocore.studio.workspace_schema import PROJECT_PAYLOAD_VERSION
from sc_neurocore.studio.workspace_store import WorkspaceStore, state_digest

_PROJECTS_DIR = os.path.join(os.path.expanduser("~"), ".sc-neurocore", "studio", "projects")

#: How long a request waits for another writer of the same workspace before it
#: is refused with HTTP 503. A request thread is a scarce resource, so this is
#: a bounded wait rather than a blocking one.
_LOCK_TIMEOUT = DEFAULT_LOCK_TIMEOUT

#: Payload version reported in save manifests; the revision document carries
#: the same value so it satisfies the evidence-bundle project contract.
_PROJECT_PAYLOAD_VERSION = PROJECT_PAYLOAD_VERSION

_IDENTIFIER_KEY_CONTEXTS = {
    "module_name": "module name",
    "signal_name": "signal name",
}
_IDENTIFIER_MAPPING_CONTEXTS = {
    "constants": "parameter name",
    "input_shapes": "input name",
    "parameters": "parameter name",
    "params": "parameter name",
}


class ProjectNameRefused(AuthoredRefusal):
    """An authored refusal of a name outside the local project namespace."""


def _validate_hdl_identifiers(payload: Any) -> None:
    """Reject workspace content that would later interpolate into HDL/MLIR source."""
    errors: list[str] = []

    def _check(value: str, context: str, path: str) -> None:
        try:
            sanitize_ident(value, context=context)
        except ValueError as exc:
            errors.append(f"{path}: {exc}")

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                key_path = f"{path}.{key}"
                if key in _IDENTIFIER_KEY_CONTEXTS and isinstance(value, str):
                    _check(value, _IDENTIFIER_KEY_CONTEXTS[key], key_path)
                if key in _IDENTIFIER_MAPPING_CONTEXTS and isinstance(value, dict):
                    context = _IDENTIFIER_MAPPING_CONTEXTS[key]
                    for ident_key in value:
                        if not isinstance(ident_key, str):
                            errors.append(f"{key_path}: {context} must be a string")
                        else:
                            _check(ident_key, context, f"{key_path}[{ident_key!r}]")
                if key == "layers" and isinstance(value, list):
                    for idx, layer in enumerate(value):
                        if isinstance(layer, dict) and isinstance(layer.get("name"), str):
                            _check(layer["name"], "layer name", f"{key_path}[{idx}].name")
                if key == "signals" and isinstance(value, list):
                    for idx, signal in enumerate(value):
                        if isinstance(signal, dict) and isinstance(signal.get("name"), str):
                            _check(signal["name"], "signal name", f"{key_path}[{idx}].name")
                _walk(value, key_path)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "project")
    if errors:
        raise ValueError("Invalid HDL-facing identifiers in project: " + "; ".join(errors))


def _ensure_dir() -> None:
    _projects_root().mkdir(parents=True, exist_ok=True)


def _projects_root() -> Path:
    """Return the resolved Studio project root."""
    return resolve_studio_project_root(legacy_root=Path(_PROJECTS_DIR))


def _safe_name(name: str) -> str:
    """Validate a project name that maps to one non-hidden entry in the project root."""
    if not isinstance(name, str):
        raise ProjectNameRefused("Invalid project name")
    raw = name.strip()
    if (
        not raw
        or raw.startswith(".")
        or "/" in raw
        or "\\" in raw
        or ":" in raw
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
        or Path(raw).is_absolute()
        or ".." in Path(raw).parts
    ):
        raise ProjectNameRefused("Invalid project name")
    if not name_fits(raw):
        raise ProjectNameRefused(
            f"The project name is too long: at most {MAX_WORKSPACE_NAME_LENGTH} characters and "
            f"{MAX_WORKSPACE_NAME_BYTES} bytes. A letter outside ASCII takes two to four bytes."
        )
    return raw


def _store() -> WorkspaceStore:
    """Return the versioned workspace store rooted at the project directory.

    The store serialises writers of one workspace across processes, so a
    request that arrives while another writer holds the same workspace waits
    rather than racing it. The wait is bounded by ``_LOCK_TIMEOUT``: a request
    thread must be released even when the other writer is stuck.
    """
    return WorkspaceStore(root=_projects_root(), lock_timeout=_LOCK_TIMEOUT)


def save_project(
    name: str,
    state: dict[str, Any],
    *,
    expected_revision: int | None = None,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Save full Studio state as a new immutable revision.

    Parameters
    ----------
    name : str
        Workspace name; one directory under the Studio project root.
    state : dict[str, Any]
        Complete Studio state to persist.
    expected_revision : int | None, default=None
        The revision the caller edited. ``None`` means the caller believes the
        workspace is new. A save from a revision that is no longer current is
        refused with :class:`~sc_neurocore.studio.workspace_store.WorkspaceConflict`
        rather than silently replacing the other editor's work.
    owner : str, default="local"
        Principal recorded as the workspace owner when creating revision 1.
    actor : str | None, default=None
        Authenticated principal requesting the save; checked against the
        workspace owner when ``is_admin`` is false.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project that the caller edited, as its load or last save reported it.
        ``None`` compares the revision number alone.

    Returns
    -------
    dict[str, Any]
        Path-free evidence metadata, including the revision written, the
        revision it descends from and the ``project_id``.

    Raises
    ------
    ValueError
        The name is unusable, the state is not an object, or it carries an
        identifier that would later interpolate into HDL or MLIR source.

    Notes
    -----
    A called function raises ``WorkspaceAccessDenied``: a non-admin attempted to modify a workspace
    owned by another actor.

    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.

    A called function raises ``WorkspaceConflict``: the workspace moved on while the caller was
    editing.
    """
    _ensure_dir()
    name = _safe_name(name)
    if not isinstance(state, dict):
        raise ValueError("Project state must be an object")
    payload_for_validation = {"name": name, "state": state}
    require_portable(payload_for_validation)
    _validate_hdl_identifiers(payload_for_validation)
    store = _store()
    revision = store.save(
        name,
        state,
        expected_revision=expected_revision,
        owner=owner,
        actor=actor,
        is_admin=is_admin,
        project_id=project_id,
    )
    # A save records its time; only a revision read from the disk may lack one.
    saved_at = cast(float, revision.saved_at)
    manifest = build_project_save_manifest(
        name=name,
        saved_at=saved_at,
        version=_PROJECT_PAYLOAD_VERSION,
        state=state,
        project_payload={
            "name": name,
            "saved_at": saved_at,
            "version": _PROJECT_PAYLOAD_VERSION,
            "state": state,
        },
    )
    public = manifest.to_public_dict()
    public["revision"] = revision.revision
    public["parent_revision"] = revision.parent
    public["project_id"] = revision.project_id
    # The digest of the revision, by which the history and the comments name this state.
    public["state_sha256"] = revision.state_sha256
    return public


def load_project(
    name: str,
    *,
    revision: int | None = None,
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Load one revision of a saved workspace, defaulting to the current one.

    Parameters
    ----------
    name : str
        Workspace name.
    revision : int | None, default=None
        Revision to read. ``None`` reads the current one; an earlier number
        reads history, which no later save can have rewritten.
    actor : str | None, default=None
        Authenticated principal requesting the read.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project that the caller means. ``None`` takes whatever has the name now.

    Returns
    -------
    dict[str, Any]
        The stored document with its ``project_id`` and the digest ``state_sha256`` of its
        state, or ``{"error": ...}`` when the workspace or the requested revision does not
        exist or is not accessible.

    Notes
    -----
    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.

    A called function raises ``WorkspaceValueNotPortable``: the revision holds a value that would
    not arrive as it is.

    A called function raises ``WorkspaceSchemaError``: the stored document is not a workspace that
    this build reads.

    A called function raises ``ValueError``: the name is unusable, or the document carries an unsafe
    HDL-facing identifier.
    """
    name = _safe_name(name)
    store = _store()
    try:
        document, project_id = store.load_project(
            name, revision=revision, actor=actor, is_admin=is_admin, project_id=project_id
        )
    except KeyError:
        target = "" if revision is None else f" revision {revision}"
        return {"error": f"Project '{name}'{target} not found"}
    _validate_hdl_identifiers(document)
    return {
        **document,
        "project_id": project_id,
        "state_sha256": state_digest(document["state"]),
    }


def list_projects(*, actor: str | None = None, is_admin: bool = True) -> list[dict[str, Any]]:
    """List every saved workspace accessible to ``actor`` with its current revision.

    A workspace whose revisions cannot be read is reported with a ``null``
    revision rather than omitted, so a corrupt store is visible instead of
    looking empty. No workspace is held, so one that another writer holds is
    listed as well and the list does not wait for it.
    """
    _ensure_dir()
    return [
        {**summary, "version": _PROJECT_PAYLOAD_VERSION}
        for summary in _store().list_workspaces(actor=actor, is_admin=is_admin)
    ]


def list_project_owners() -> tuple[WorkspaceOwner, ...]:
    """Return every stored project with its owner, for an administrator.

    Returns
    -------
    tuple[WorkspaceOwner, ...]
        One entry for each project, by name. The owner is None when the project belongs to
        nobody.
    """
    return workspace_owners(_store())


def assign_project_owner(
    name: str,
    owner: str,
    *,
    current_owner: str | None = None,
    project_id: str | None = None,
    before_write: Callable[[str | None], None] | None = None,
) -> OwnerAssignment:
    """Give one project to an account, on the word of an administrator.

    Parameters
    ----------
    name : str
        Project name.
    owner : str
        Principal id of the account that receives the project. The caller has checked it.
    current_owner : str | None, default=None
        The owner that the caller was shown, or None for a project that belongs to nobody.
    project_id : str | None, default=None
        The project that the caller was shown. None accepts whatever has the name.
    before_write : Callable[[str | None], None] | None, default=None
        Called with the previous owner before the change; an error it raises prevents it.

    Returns
    -------
    OwnerAssignment
        The owner before and after.

    Notes
    -----
    A called function raises ``ProjectNameRefused`` if the name cannot belong to a project.
    """
    return assign_workspace_owner(
        _store(),
        _safe_name(name),
        owner,
        current_owner=current_owner,
        project_id=project_id,
        before_write=before_write,
    )


def delete_project(
    name: str,
    *,
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Move a workspace to the recoverable trash.

    Nothing is erased: the workspace and its whole revision history move
    aside, and :func:`restore_project` brings them back. The returned token
    identifies the deleted copy.

    Parameters
    ----------
    name : str
        Workspace name.
    actor : str | None, default=None
        Authenticated principal requesting the deletion.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project that the caller means. ``None`` takes whatever has the name now.

    Returns
    -------
    dict[str, Any]
        ``deleted`` name, ``recoverable`` and ``token``; or an ``error`` when there is no
        such workspace.

    Notes
    -----
    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.
    """
    name = _safe_name(name)
    store = _store()
    try:
        destination = store.delete(name, actor=actor, is_admin=is_admin, project_id=project_id)
    except KeyError:
        return {"error": f"Project '{name}' not found"}
    return {"deleted": name, "recoverable": True, "token": destination.name}


def list_deleted_projects(
    *, actor: str | None = None, is_admin: bool = True
) -> list[dict[str, Any]]:
    """List the accessible workspaces waiting in the recoverable trash, newest first."""
    return [dict(entry) for entry in _store().deleted(actor=actor, is_admin=is_admin)]


def restore_project(
    token: str,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Restore one deleted workspace under its original name.

    Restoring onto a name that is in use is refused rather than performed:
    overwriting a live workspace is the loss this store exists to prevent.

    Parameters
    ----------
    token : str
        The recovery token of the deleted workspace.
    actor : str | None, default=None
        Authenticated principal checked against the owner of the workspace.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.

    Returns
    -------
    dict[str, Any]
        The name with its revision and ``project_id``, or an ``error`` when no accessible
        deleted workspace has the token.

    Raises
    ------
    ProjectNameRefused
        The token is no recovery token.

    Notes
    -----
    A called function raises ``WorkspaceNameTaken``: the name is in use.
    """
    try:
        clean_token = validate_trash_token(token)
    except ValueError as exc:
        raise ProjectNameRefused(str(exc)) from None
    store = _store()
    try:
        name = store.restore(clean_token, actor=actor, is_admin=is_admin)
    except KeyError:
        return {"error": "Deleted project not found"}
    return {
        "restored": name,
        "revision": store.head_revision(name),
        "project_id": store.project_id(name),
    }


def branch_refused_edit(
    name: str,
    state: Mapping[str, Any],
    *,
    base_revision: int,
    branch_name: str | None = None,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Keep an edit a save conflict refused, as a branch of its own.

    A conflicting save is refused so it cannot overwrite the other editor's
    work. Without this the refused edit exists only in the browser that made
    it, and the conflict message asks for it to be reapplied by hand. Here it
    becomes the first revision of its own workspace, so both edits survive.

    Parameters
    ----------
    name : str
        Workspace whose save was refused.
    state : Mapping[str, Any]
        The refused Studio state.
    base_revision : int
        Revision the editor was working from.
    branch_name : str | None, default=None
        Name for the branch; defaults to one naming the source and revision.
    owner : str, default="local"
        Principal recorded as owner of the newly branched workspace.
    actor : str | None, default=None
        Authenticated principal requesting the branch.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project the edit was made against; ``None`` takes whatever has the name now.

    Returns
    -------
    dict[str, Any]
        ``branched`` name, the source ``from``, ``base_revision``, and the ``revision`` and
        ``project_id`` of the branch; or an ``error`` when the source workspace or revision
        does not exist.

    Notes
    -----
    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.
    """
    name = _safe_name(name)
    store = _store()
    target = _safe_name(branch_name) if branch_name else None
    try:
        created = store.branch_conflicting_edit(
            name,
            state,
            base_revision=base_revision,
            branch_name=target,
            owner=owner,
            actor=actor,
            is_admin=is_admin,
            project_id=project_id,
        )
    except KeyError:
        return {"error": f"Project '{name}' revision {base_revision} not found"}
    return {
        "branched": created.name,
        "from": name,
        "base_revision": base_revision,
        "revision": created.revision,
        "project_id": created.project_id,
    }


def fork_project(
    name: str,
    new_name: str,
    *,
    revision: int | None = None,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Copy one revision of a workspace into a new one.

    The source workspace is untouched; the fork starts at revision 1.

    Parameters
    ----------
    name : str
        Workspace to copy from.
    new_name : str
        Name of the copy.
    revision : int | None, default=None
        Revision to copy; None copies the current one.
    owner : str, default="local"
        Owner recorded on the copy.
    actor : str | None, default=None
        Authenticated principal checked against the source workspace.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project to copy from; None takes whatever has the name now.

    Returns
    -------
    dict[str, Any]
        The names of both workspaces with the revision and the ``project_id`` of the copy, or
        an ``error`` when the source or its revision does not exist or is not accessible.

    Notes
    -----
    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.

    A called function raises ``WorkspaceConflict``: a workspace of the new name already exists.
    """
    name = _safe_name(name)
    new_name = _safe_name(new_name)
    store = _store()
    try:
        created = store.fork(
            name,
            new_name,
            revision=revision,
            owner=owner,
            actor=actor,
            is_admin=is_admin,
            project_id=project_id,
        )
    except KeyError:
        return {"error": f"Project '{name}' not found"}
    return {
        "forked": new_name,
        "from": name,
        "revision": created.revision,
        "project_id": created.project_id,
    }


def project_revisions(
    name: str,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> list[dict[str, Any]]:
    """Return every stored revision of one workspace that can be read, oldest first.

    Parameters
    ----------
    name : str
        Workspace name.
    actor : str | None, default=None
        The account that asks, or None for the local user.
    is_admin : bool, default=True
        Whether the account may read every workspace.

    Returns
    -------
    list[dict[str, Any]]
        The public fields of each revision. It is empty when the workspace is stored and
        none of its revisions can be read.

    Raises
    ------
    KeyError
        Nothing is stored under the name, or the account may not read it.
    """
    safe = _safe_name(name)
    store = _store()
    revisions = store.revisions(safe, actor=actor, is_admin=is_admin)
    if not revisions and store.project_id(safe) is None and not store.exists(safe):
        raise KeyError(safe)
    return [revision.to_public_dict() for revision in revisions]


def review_comments(
    name: str,
    *,
    revision: int | None = None,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Return a workspace's review comments, each checked against its revision.

    Notes
    -----
    A called function raises ``KeyError``: the workspace does not exist or is not accessible.
    """
    from sc_neurocore.studio.workspace_review import WorkspaceReviewMissing, list_comments

    safe = _safe_name(name)
    store = _store()
    if not store.owner_allowed(safe, actor=actor, is_admin=is_admin):
        raise WorkspaceReviewMissing(safe)
    return list_comments(store, safe, revision=revision)


def comment_on_revision(
    name: str,
    revision: int,
    *,
    author: str,
    body: str,
    reply_to: str | None = None,
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
    state_sha256: str | None = None,
    submission_key: str | None = None,
) -> dict[str, Any]:
    """Append a review comment bound to one immutable revision.

    Parameters
    ----------
    name : str
        Workspace name.
    revision : int
        Number of the revision that the comment is about.
    author : str
        Principal who wrote the comment.
    body : str
        Text of the comment.
    reply_to : str | None, default=None
        Id of the comment that this one answers.
    actor : str | None, default=None
        Authenticated principal checked against the workspace's owner.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project that the author read; ``None`` takes whatever has the name now.
    state_sha256 : str | None, default=None
        Digest of the state that the author read; ``None`` does not compare it.
    submission_key : str | None, default=None
        Name of this submission; sent again, it returns the comment that it stored.

    Returns
    -------
    dict[str, Any]
        The stored comment.

    Raises
    ------
    WorkspaceReviewMissing
        If the revision does not exist.

    Notes
    -----
    A called function raises ``KeyError``: the workspace or the revision does not exist or is not
    accessible.

    A called function raises ``WorkspaceReviewRefused``: the comment is empty or too long, replies
    to a comment on another revision, or its submission key belongs to another comment of this
    author.

    A called function raises ``ProjectNameRefused``: the project name cannot address one local
    workspace.

    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.

    A called function raises ``WorkspaceReviewStateChanged``: the revision does not hold the state
    any more that the comment is about.

    A called function raises ``WorkspaceReviewStorageError``: the stored comments, or the revision
    that the comment is about, cannot be read safely.
    """
    from sc_neurocore.studio.workspace_review import WorkspaceReviewMissing, add_comment

    safe = _safe_name(name)
    store = _store()
    if not store.owner_allowed(safe, actor=actor, is_admin=is_admin):
        raise WorkspaceReviewMissing(safe)
    comment = add_comment(
        store,
        safe,
        revision,
        author=author,
        body=body,
        reply_to=reply_to,
        project_id=project_id,
        state_sha256=state_sha256,
        submission_key=submission_key,
    )
    return comment.public()


def export_project(
    name: str,
    *,
    revision: int | None = None,
    actor: str | None = None,
    is_admin: bool = True,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Return one revision as a self-contained document for transfer.

    Parameters
    ----------
    name : str
        Workspace to export.
    revision : int | None, default=None
        Revision to export; None exports the current one.
    actor : str | None, default=None
        Authenticated principal checked against the workspace.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project to export; None takes whatever has the name now.

    Returns
    -------
    dict[str, Any]
        The document, or an ``error`` when the workspace or its revision does not exist or is
        not accessible.

    Notes
    -----
    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.
    """
    name = _safe_name(name)
    try:
        return _store().export_document(
            name, revision=revision, actor=actor, is_admin=is_admin, project_id=project_id
        )
    except KeyError:
        return {"error": f"Project '{name}' not found"}


def import_project(
    name: str,
    document: dict[str, Any],
    *,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Create a workspace from an exported document.

    Parameters
    ----------
    name : str
        Name of the new workspace.
    document : dict[str, Any]
        The document that :func:`export_project` returned.
    owner : str, default="local"
        Account that owns the new workspace.
    actor : str | None, default=None
        Account that imports it.
    is_admin : bool, default=True
        Whether that account may act on every workspace.

    Returns
    -------
    dict[str, Any]
        The name, the first revision and the identity of the new project.

    Notes
    -----
    A called function raises ``WorkspaceSchemaError``: the document is no workspace, or a later
    release wrote it. Nothing is stored.
    """
    name = _safe_name(name)
    created = _store().import_document(name, document, owner=owner, actor=actor, is_admin=is_admin)
    return {
        "imported": name,
        "revision": created.revision,
        "project_id": created.project_id,
    }
