# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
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

import logging
import os
from pathlib import Path
from collections.abc import Mapping
from typing import Any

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
from sc_neurocore.studio.workspace_lock import DEFAULT_LOCK_TIMEOUT, MAX_WORKSPACE_NAME_LENGTH
from sc_neurocore.studio.workspace_schema import PROJECT_PAYLOAD_VERSION, WorkspaceSchemaError
from sc_neurocore.studio.workspace_store import WorkspaceStore

_PROJECTS_DIR = os.path.join(os.path.expanduser("~"), ".sc-neurocore", "studio", "projects")

logger = logging.getLogger(__name__)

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
                        if isinstance(ident_key, str):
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
        or len(raw) > MAX_WORKSPACE_NAME_LENGTH
        or raw.startswith(".")
        or "/" in raw
        or "\\" in raw
        or ":" in raw
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
        or Path(raw).is_absolute()
        or ".." in Path(raw).parts
    ):
        raise ProjectNameRefused("Invalid project name")
    return raw


def _safe_path(name: str) -> Path:
    """Build a resolved project file path confined to the Studio project root."""
    safe = _safe_name(name)
    root = _projects_root()
    path = (root / f"{safe}.json").resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError("Invalid project name") from None
    if path.parent != root:
        raise ValueError("Invalid project name")
    return path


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
) -> dict[str, Any]:
    """Save full Studio state as a new immutable revision.

    Parameters
    ----------
    name:
        Workspace name; one directory under the Studio project root.
    state:
        Complete Studio state to persist.
    expected_revision:
        The revision the caller edited. ``None`` means the caller believes the
        workspace is new. A save from a revision that is no longer current is
        refused with :class:`~sc_neurocore.studio.workspace_store.WorkspaceConflict`
        rather than silently replacing the other editor's work.
    owner:
        Principal recorded as the workspace owner when creating revision 1.
    actor:
        Authenticated principal requesting the save; checked against the
        workspace owner when ``is_admin`` is false.
    is_admin:
        Whether the caller holds administrative privilege.

    Returns
    -------
    dict[str, Any]
        Path-free evidence metadata, including the revision written and the
        revision it descends from.

    Raises
    ------
    ValueError
        The name is unusable, the state is not an object, or it carries an
        identifier that would later interpolate into HDL or MLIR source.
    WorkspaceAccessDenied
        A non-admin attempted to modify a workspace owned by another actor.
    WorkspaceConflict
        The workspace moved on while the caller was editing.
    """
    _ensure_dir()
    name = _safe_name(name)
    if not isinstance(state, dict):
        raise ValueError("Project state must be an object")
    payload_for_validation = {"name": name, "state": state}
    _validate_hdl_identifiers(payload_for_validation)
    store = _store()
    revision = store.save(
        name,
        state,
        expected_revision=expected_revision,
        owner=owner,
        actor=actor,
        is_admin=is_admin,
    )
    manifest = build_project_save_manifest(
        name=name,
        saved_at=revision.saved_at,
        version=_PROJECT_PAYLOAD_VERSION,
        state=state,
        project_payload={
            "name": name,
            "saved_at": revision.saved_at,
            "version": _PROJECT_PAYLOAD_VERSION,
            "state": state,
        },
    )
    public = manifest.to_public_dict()
    public["revision"] = revision.revision
    public["parent_revision"] = revision.parent
    return public


def load_project(
    name: str,
    *,
    revision: int | None = None,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Load one revision of a saved workspace, defaulting to the current one.

    Parameters
    ----------
    name:
        Workspace name.
    revision:
        Revision to read. ``None`` reads the current one; an earlier number
        reads history, which no later save can have rewritten.
    actor:
        Authenticated principal requesting the read.
    is_admin:
        Whether the caller holds administrative privilege.

    Returns
    -------
    dict[str, Any]
        The stored document, or ``{"error": ...}`` when the workspace or the
        requested revision does not exist or is not accessible.

    Raises
    ------
    ValueError
        The name is unusable, the stored document is not a workspace this
        build reads, or it carries an unsafe HDL-facing identifier.
    """
    name = _safe_name(name)
    store = _store()
    try:
        document = store.load(name, revision=revision, actor=actor, is_admin=is_admin)
    except KeyError:
        target = "" if revision is None else f" revision {revision}"
        return {"error": f"Project '{name}'{target} not found"}
    except WorkspaceSchemaError as exc:
        raise ValueError(f"Invalid project payload: {exc}") from exc
    stored_name = document.get("name")
    if stored_name is not None and _safe_name(str(stored_name)) != name:
        raise ValueError("Invalid project payload: inconsistent project name")
    _validate_hdl_identifiers(document)
    return document


def list_projects(*, actor: str | None = None, is_admin: bool = True) -> list[dict[str, Any]]:
    """List every saved workspace accessible to ``actor`` with its current revision.

    A workspace whose revisions cannot be read is reported with a ``null``
    revision rather than omitted, so a corrupt store is visible instead of
    looking empty.
    """
    _ensure_dir()
    store = _store()
    projects: list[dict[str, Any]] = []
    for summary in store.list_workspaces(actor=actor, is_admin=is_admin):
        name = str(summary["name"])
        try:
            document = store.load(name, actor=actor, is_admin=is_admin)
            saved_at = document.get("saved_at")
        except (KeyError, WorkspaceSchemaError):
            saved_at = None
        projects.append(
            {
                "name": name,
                "revision": summary["revision"],
                "revision_count": summary["revision_count"],
                "saved_at": saved_at,
                "version": _PROJECT_PAYLOAD_VERSION,
            }
        )
    return projects


def delete_project(
    name: str,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Move a workspace to the recoverable trash.

    Nothing is erased: the workspace and its whole revision history move
    aside, and :func:`restore_project` brings them back. The returned token
    identifies the deleted copy.
    """
    name = _safe_name(name)
    store = _store()
    try:
        destination = store.delete(name, actor=actor, is_admin=is_admin)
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
    return {"restored": name, "revision": store.head_revision(name)}


def branch_refused_edit(
    name: str,
    state: Mapping[str, Any],
    *,
    base_revision: int,
    branch_name: str | None = None,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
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
    branch_name : str, optional
        Name for the branch; defaults to one naming the source and revision.
    owner : str, default="local"
        Principal recorded as owner of the newly branched workspace.
    actor : str or None, optional
        Authenticated principal requesting the branch.
    is_admin : bool, default=True
        Whether the caller holds administrative privilege.

    Returns
    -------
    dict
        ``branched`` name, the source ``from``, and ``base_revision``; or an
        ``error`` when the source workspace or revision does not exist.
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
        )
    except KeyError:
        return {"error": f"Project '{name}' revision {base_revision} not found"}
    return {
        "branched": created.name,
        "from": name,
        "base_revision": base_revision,
        "revision": created.revision,
    }


def fork_project(
    name: str,
    new_name: str,
    *,
    revision: int | None = None,
    owner: str = "local",
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Copy one revision of a workspace into a new one.

    The source workspace is untouched; the fork starts at revision 1.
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
        )
    except KeyError:
        return {"error": f"Project '{name}' not found"}
    return {"forked": new_name, "from": name, "revision": created.revision}


def project_revisions(
    name: str,
    *,
    actor: str | None = None,
    is_admin: bool = True,
) -> list[dict[str, Any]]:
    """Return every stored revision of one workspace, oldest first."""
    return [
        revision.to_public_dict()
        for revision in _store().revisions(_safe_name(name), actor=actor, is_admin=is_admin)
    ]


def review_comments(
    name: str,
    *,
    revision: int | None = None,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Return a workspace's review comments, each checked against its revision.

    Raises
    ------
    KeyError
        The workspace does not exist or is not accessible.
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
) -> dict[str, Any]:
    """Append a review comment bound to one immutable revision.

    Raises
    ------
    KeyError
        The workspace or the revision does not exist or is not accessible.
    WorkspaceReviewRefused
        The comment is empty or too long, or replies to a comment on another revision.
    ProjectNameRefused
        The project name cannot address one local workspace.
    WorkspaceReviewStorageError
        Saved review or revision data cannot be read safely.
    """
    from dataclasses import asdict

    from sc_neurocore.studio.workspace_review import WorkspaceReviewMissing, add_comment

    safe = _safe_name(name)
    store = _store()
    if not store.owner_allowed(safe, actor=actor, is_admin=is_admin):
        raise WorkspaceReviewMissing(safe)
    comment = add_comment(store, safe, revision, author=author, body=body, reply_to=reply_to)
    return asdict(comment)


def export_project(
    name: str,
    *,
    revision: int | None = None,
    actor: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Return one revision as a self-contained document for transfer."""
    name = _safe_name(name)
    try:
        return _store().export_document(name, revision=revision, actor=actor, is_admin=is_admin)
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
    """Create a workspace from an exported document."""
    name = _safe_name(name)
    store = _store()
    try:
        created = store.import_document(name, document, owner=owner, actor=actor, is_admin=is_admin)
    except WorkspaceSchemaError:
        logger.exception("Studio workspace import rejected for %s", name)
        return {"error": "Invalid workspace document"}
    return {"imported": name, "revision": created.revision}
