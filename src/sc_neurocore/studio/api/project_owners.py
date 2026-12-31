# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio administration of project owners

"""Let an administrator see who owns each project and give a project to an account."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.api.security import _studio_timestamp_utc
from sc_neurocore.studio.platform import (
    AuditEvent,
    AuditSinkError,
    Principal,
    load_studio_identity_store,
)
from sc_neurocore.studio.project import (
    ProjectNameRefused,
    assign_project_owner,
    list_project_owners,
)
from sc_neurocore.studio.workspace_ownership import WorkspaceOwnerChanged, WorkspaceOwnerRefused

OWNER_ROUTE = "/api/studio/projects/{name}/owner"


class ProjectOwnerBody(BaseModel):
    """The account that receives a project, and the one that has it now."""

    model_config = ConfigDict(extra="forbid")

    owner: str = Field(min_length=1, max_length=256)
    current_owner: str | None = None
    project_id: str | None = None


def _usable_principals(context: StudioApiContext) -> frozenset[str]:
    """Return the principal ids of the accounts that can sign in now.

    Parameters
    ----------
    context : StudioApiContext
        Shared runtime state with the place of the accounts.

    Returns
    -------
    frozenset[str]
        Active accounts and users whose expiry is not reached.

    Raises
    ------
    HTTPException
        409 when Studio runs without accounts, 503 when their file cannot be read.
    """
    path = context.settings.identity_file_path
    if path is None:
        raise HTTPException(409, "identity_store_unavailable")
    try:
        store = load_studio_identity_store(Path(path))
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "identity_store_unhealthy") from exc
    now = datetime.now(timezone.utc)
    accounts = [
        *((one.principal_id, one.active, one.expires_at_utc) for one in store.service_accounts),
        *((one.principal_id, one.active, one.expires_at_utc) for one in store.browser_users),
    ]
    return frozenset(
        principal
        for principal, active, expiry in accounts
        if active and (expiry is None or now < expiry)
    )


def build_project_owner_router(context: StudioApiContext) -> APIRouter:
    """Build the routes that list and change the owners of stored projects.

    Parameters
    ----------
    context : StudioApiContext
        Shared runtime state: the settings, the accounts and the audit log.

    Returns
    -------
    APIRouter
        One route that reads and one that writes, both for administrators.
    """
    router = APIRouter()

    @router.get("/api/studio/projects/owners")
    def api_project_owners() -> dict[str, list[dict[str, Any]]]:
        """List every project with its owner and whether that account can sign in."""
        usable = _usable_principals(context)
        return {
            "projects": [
                {
                    "name": entry.name,
                    "owner": entry.owner,
                    "owner_active": entry.owner in usable,
                    "project_id": entry.project_id,
                }
                for entry in _safe(list_project_owners)
            ]
        }

    @router.post(OWNER_ROUTE)
    def api_assign_project_owner(
        name: str, body: ProjectOwnerBody, request: Request
    ) -> dict[str, Any]:
        """Give a project to an account that can sign in.

        ``current_owner`` is the account that has the project now, left out when it belongs
        to nobody. The revisions, the comments and the recordings stay as they are. The audit
        log receives the change before it is made.
        """
        if body.owner not in _usable_principals(context):
            raise HTTPException(422, "No account that can sign in has this principal id.")
        actor = getattr(request.state, "studio_principal", None)
        request_id = getattr(request.state, "studio_request_id", None)

        def _audit(previous: str | None) -> None:
            context.studio_audit_sink.record(
                AuditEvent(
                    action="studio.project.owner.assign",
                    decision="allow",
                    principal_id=actor.principal_id if isinstance(actor, Principal) else None,
                    reason=f"project {name!r}: owner {previous!r} to {body.owner!r}",
                    request_id=request_id if isinstance(request_id, str) else None,
                    route=OWNER_ROUTE,
                    timestamp_utc=_studio_timestamp_utc(),
                )
            )

        def _assign() -> dict[str, Any]:
            try:
                assignment = assign_project_owner(
                    name,
                    body.owner,
                    current_owner=body.current_owner,
                    project_id=body.project_id,
                    before_write=_audit,
                )
            except WorkspaceOwnerChanged as exc:
                raise HTTPException(409, exc.to_public_detail()) from None
            except (ProjectNameRefused, WorkspaceOwnerRefused) as exc:
                raise HTTPException(422, str(exc)) from None
            except KeyError:
                raise HTTPException(404, "Project not found") from None
            except AuditSinkError as exc:
                raise HTTPException(503, "audit_append_failed") from exc
            return {
                "changed": assignment.changed,
                "name": assignment.name,
                "owner": assignment.owner,
                "previous_owner": assignment.previous_owner,
            }

        return dict(_safe(_assign))

    return router


__all__ = ["ProjectOwnerBody", "build_project_owner_router"]
