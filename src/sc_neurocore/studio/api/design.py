# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio project and network-design routes

"""Persist Studio projects and adapt network-canvas graph operations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.network_execution import GraphExecutionFailure
from sc_neurocore.studio.network_graph_spec import analyse_graph
from sc_neurocore.studio.network_notebook import network_notebook
from sc_neurocore.studio.network_nir import (
    NIRMappingRefused,
    decode_nir_upload,
    graph_to_nir_file,
)
from sc_neurocore.studio.nir_dependency import require_studio_nir
from sc_neurocore.studio.network_graph import (
    GraphEnvelopeFormatTypeError,
    GraphEnvelopeRefusal,
    GraphRejected,
    available_models as graph_available_models,
    create_population,
    create_projection,
    graph_issues,
    envelope_to_graph,
    population_model_contract,
    simulate_graph,
)
from sc_neurocore.studio.platform.nir_import_process import (
    NIR_IMPORT_PROCESS_TASK,
    NIR_IMPORT_SEED,
    imported_nir_graph,
)
from sc_neurocore.studio.project import (
    ProjectNameRefused,
    branch_refused_edit,
    delete_project,
    export_project,
    fork_project,
    import_project,
    list_deleted_projects,
    list_projects,
    load_project,
    project_revisions,
    restore_project,
    save_project,
)
from sc_neurocore.studio.workspace_store import WorkspaceAccessDenied


class ReviewCommentBody(BaseModel):
    """A review comment on one revision."""

    model_config = ConfigDict(extra="forbid")

    body: str
    reply_to: str | None = None
    project_id: str | None = None
    state_sha256: str | None = None
    submission_key: str | None = None


def _stated_project(data: dict[str, Any]) -> str | None:
    """Return the project that a request says it was made for, or None when it does not say."""
    project_id = data.get("project_id")
    if project_id is not None and not isinstance(project_id, str):
        raise HTTPException(422, "project_id must be the text that the project was opened with")
    return project_id


def _project_access(request: Request) -> tuple[str, bool]:
    """Return ``(actor_id, is_admin)`` for the current Studio request.

    Only the local single-user profile, which enforces no route policy, acts as the
    local administrator without a principal. Wherever route policies are enforced, a
    project call that reaches its handler without a principal is refused here as
    well, whatever its route's policy says, so a misclassified route cannot open
    every workspace.

    Parameters
    ----------
    request : Request
        The current request; its state carries the authenticated principal and its
        application state the runtime settings.

    Returns
    -------
    tuple[str, bool]
        The actor id and whether the actor administers every workspace.

    Raises
    ------
    HTTPException
        With status 401, if the request has no principal.

    Notes
    -----
    A called function raises ``fastapi.HTTPException``: 401 ``missing_principal`` when route
    policies are enforced, the profile is not ``development``, or the runtime settings are absent,
    and the request carries no principal.
    """
    principal = getattr(request.state, "studio_principal", None)
    if principal is None:
        settings = getattr(request.app.state, "studio_runtime_settings", None)
        # The production profile refuses on its own too, so the guarantee does not rest
        # on the validation that ties it to route-policy enforcement.
        if (
            settings is None
            or settings.enforce_route_policies
            or getattr(settings, "deployment_profile", "development") != "development"
        ):
            raise HTTPException(401, "missing_principal")
        return "local", True
    return str(principal.principal_id), "studio.admin" in principal.roles


def _run_project_call(fn: Callable[[], Any]) -> Any:
    """Translate workspace authorisation and name refusals into HTTP status codes."""
    try:
        return fn()
    except WorkspaceAccessDenied:
        raise HTTPException(403, "Project access denied") from None
    except ProjectNameRefused as exc:
        raise HTTPException(422, str(exc)) from None


def _import_nir_upload(context: StudioApiContext, content_base64: object) -> dict[str, Any]:
    """Let a worker process read an uploaded NIR file and return the graph it found."""
    content = decode_nir_upload(
        content_base64, max_bytes=context.studio_job_manager.max_seed_file_bytes
    )
    record = context.finish_studio_process_job(
        kind="analysis",
        owner="studio-nir-import",
        task_path=NIR_IMPORT_PROCESS_TASK,
        payload={},
        seed_inputs={NIR_IMPORT_SEED: content},
    )
    return imported_nir_graph(record)


def build_design_router(context: StudioApiContext) -> APIRouter:
    """Build the project and network-design router over shared Studio runtime state."""
    router = APIRouter()

    @router.post("/api/project/save")
    def api_project_save(data: dict[str, Any], request: Request) -> Any:
        """Save Studio state as a new immutable workspace revision.

        ``expected_revision`` is the revision the caller loaded. Omitting it
        claims the workspace is new; saving from a revision that is no longer
        current is refused by the error boundary with HTTP 409 and the revision
        that is current, so a second editor is told rather than overwritten.
        ``project_id`` is the one the caller loaded. It is refused with HTTP 409
        when the name belongs to another project by now.
        """
        name = data.get("name", "")
        state = data.get("state", {})
        if not name:
            raise HTTPException(422, "Project name required")
        expected = data.get("expected_revision")
        if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int)):
            raise HTTPException(422, "expected_revision must be an integer revision number")
        project_id = _stated_project(data)
        actor, is_admin = _project_access(request)
        return _safe(
            lambda: _run_project_call(
                lambda: save_project(
                    name,
                    state,
                    expected_revision=expected,
                    owner=actor,
                    actor=actor,
                    is_admin=is_admin,
                    project_id=project_id,
                )
            )
        )

    @router.get("/api/project/list")
    def api_project_list(request: Request) -> Any:
        """List saved workspaces with their current revision and history depth."""
        actor, is_admin = _project_access(request)
        return _safe(lambda: list_projects(actor=actor, is_admin=is_admin))

    @router.get("/api/project/load/{name}")
    def api_project_load(name: str, request: Request, revision: int | None = None) -> Any:
        """Load one workspace revision, defaulting to the current one.

        This address also has the form of ``/api/project/{name}/export``, ``/revisions``,
        ``/comments`` and ``/datasets`` of a project called ``load``. For every project
        these four are answered below ``/api/projects/{name}`` too, which means one thing only.
        """
        actor, is_admin = _project_access(request)
        result = _safe(
            lambda: _run_project_call(
                lambda: load_project(name, revision=revision, actor=actor, is_admin=is_admin)
            )
        )
        if "error" in result:
            raise HTTPException(404, result["error"])
        return result

    @router.get("/api/projects/{name}/revisions")
    @router.get("/api/project/{name}/revisions")
    def api_project_revisions(name: str, request: Request) -> Any:
        """List every stored revision of one workspace, oldest first.

        The answer is HTTP 404 when nothing is stored under the name, for every account.
        """
        actor, is_admin = _project_access(request)

        def run() -> Any:
            try:
                return {
                    "name": name,
                    "revisions": project_revisions(name, actor=actor, is_admin=is_admin),
                }
            except KeyError:
                raise HTTPException(404, f"Project '{name}' not found") from None

        return _safe(lambda: _run_project_call(run))

    @router.get("/api/projects/{name}/comments")
    @router.get("/api/project/{name}/comments")
    def api_project_comments(name: str, request: Request, revision: int | None = None) -> Any:
        """List a workspace's review comments, each checked against its revision."""
        from sc_neurocore.studio.project import review_comments
        from sc_neurocore.studio.workspace_review import WorkspaceReviewMissing

        actor, is_admin = _project_access(request)

        def run() -> Any:
            try:
                return review_comments(name, revision=revision, actor=actor, is_admin=is_admin)
            except WorkspaceReviewMissing:
                raise HTTPException(404, f"Project '{name}' not found") from None

        return _safe(lambda: _run_project_call(run))

    @router.post("/api/project/{name}/revisions/{revision}/comments")
    def api_project_comment(
        name: str, revision: int, comment: ReviewCommentBody, request: Request
    ) -> Any:
        """Comment on one immutable revision; the author is the request's principal.

        A request whose answer was lost can be sent again with the same ``submission_key``:
        the answer is then the comment that the first one stored.
        """
        from sc_neurocore.studio.project import comment_on_revision
        from sc_neurocore.studio.workspace_review import (
            WorkspaceReviewMissing,
            WorkspaceReviewRefused,
        )

        actor, is_admin = _project_access(request)

        def run() -> Any:
            try:
                return comment_on_revision(
                    name,
                    revision,
                    author=actor,
                    body=comment.body,
                    reply_to=comment.reply_to,
                    actor=actor,
                    is_admin=is_admin,
                    project_id=comment.project_id,
                    state_sha256=comment.state_sha256,
                    submission_key=comment.submission_key,
                )
            except WorkspaceReviewMissing:
                raise HTTPException(404, f"Project '{name}' has no revision {revision}") from None
            except WorkspaceReviewRefused as exc:
                raise HTTPException(422, str(exc)) from None

        return _safe(lambda: _run_project_call(run))

    @router.post("/api/project/{name}/fork")
    def api_project_fork(name: str, data: dict[str, Any], request: Request) -> Any:
        """Copy one revision of a workspace into a new one, leaving the source alone.

        ``project_id`` in the body is the project to copy from. Nothing is copied, with
        HTTP 409, when the name belongs to another project by now.
        """
        new_name = data.get("new_name", "")
        if not new_name:
            raise HTTPException(422, "new_name required")
        revision = data.get("revision")
        if revision is not None and (isinstance(revision, bool) or not isinstance(revision, int)):
            raise HTTPException(422, "revision must be an integer revision number")
        project_id = _stated_project(data)
        actor, is_admin = _project_access(request)
        result = _safe(
            lambda: _run_project_call(
                lambda: fork_project(
                    name,
                    new_name,
                    revision=revision,
                    owner=actor,
                    actor=actor,
                    is_admin=is_admin,
                    project_id=project_id,
                )
            )
        )
        if "error" in result:
            raise HTTPException(404, result["error"])
        return result

    @router.post("/api/project/{name}/branch-refused-edit")
    def api_project_branch_refused_edit(name: str, data: dict[str, Any], request: Request) -> Any:
        """Keep an edit that a save conflict refused, as a branch of its own.

        `POST /api/project/save` refuses a save made from a stale revision so it
        cannot overwrite the other editor's work. That leaves the refused edit
        only in the browser that made it. Posting it here stores it as the first
        revision of its own workspace, so both edits survive and can be
        reconciled afterwards rather than one being retyped.
        """
        state = data.get("state")
        if not isinstance(state, dict):
            raise HTTPException(422, "state required")
        base_revision = data.get("base_revision")
        if isinstance(base_revision, bool) or not isinstance(base_revision, int):
            raise HTTPException(422, "base_revision must be an integer revision number")
        branch_name = data.get("branch_name")
        if branch_name is not None and not isinstance(branch_name, str):
            raise HTTPException(422, "branch_name must be a string")
        project_id = _stated_project(data)
        actor, is_admin = _project_access(request)
        result = _safe(
            lambda: _run_project_call(
                lambda: branch_refused_edit(
                    name,
                    state,
                    base_revision=base_revision,
                    branch_name=branch_name,
                    owner=actor,
                    actor=actor,
                    is_admin=is_admin,
                    project_id=project_id,
                )
            )
        )
        if "error" in result:
            raise HTTPException(404, result["error"])
        return result

    @router.delete("/api/project/{name}")
    def api_project_delete(name: str, request: Request, project_id: str | None = None) -> Any:
        """Move a workspace to the recoverable trash; nothing is erased.

        ``project_id`` is the one the caller was shown. The deletion is refused with HTTP 409
        when the name belongs to another project by now.
        """
        actor, is_admin = _project_access(request)
        result = _safe(
            lambda: _run_project_call(
                lambda: delete_project(name, actor=actor, is_admin=is_admin, project_id=project_id)
            )
        )
        if "error" in result:
            raise HTTPException(404, result["error"])
        return result

    @router.get("/api/project/deleted")
    def api_project_deleted(request: Request) -> Any:
        """List the workspaces waiting in the recoverable trash."""
        actor, is_admin = _project_access(request)
        return _safe(lambda: {"deleted": list_deleted_projects(actor=actor, is_admin=is_admin)})

    @router.post("/api/project/restore")
    def api_project_restore(data: dict[str, Any], request: Request) -> Any:
        """Restore one deleted workspace under its original name."""
        token = data.get("token", "")
        if not token:
            raise HTTPException(422, "token required")
        actor, is_admin = _project_access(request)
        result = _safe(
            lambda: _run_project_call(
                lambda: restore_project(token, actor=actor, is_admin=is_admin)
            )
        )
        if "error" in result:
            raise HTTPException(404, result["error"])
        return result

    @router.get("/api/projects/{name}/export")
    @router.get("/api/project/{name}/export")
    def api_project_export(
        name: str, request: Request, revision: int | None = None, project_id: str | None = None
    ) -> Any:
        """Export one revision as a self-contained transfer document.

        ``project_id`` is the project to export. The request is refused with HTTP 409 when
        the name belongs to another project by now.
        """
        actor, is_admin = _project_access(request)
        result = _safe(
            lambda: _run_project_call(
                lambda: export_project(
                    name,
                    revision=revision,
                    actor=actor,
                    is_admin=is_admin,
                    project_id=project_id,
                )
            )
        )
        if "error" in result:
            raise HTTPException(404, result["error"])
        return result

    @router.post("/api/project/import")
    def api_project_import(data: dict[str, Any], request: Request) -> Any:
        """Create a workspace from an exported document.

        A document that is no workspace is refused with HTTP 422 and the reason, in the
        form of every other project that cannot be opened.
        """
        name = data.get("name", "")
        document = data.get("document")
        if not name or not isinstance(document, dict):
            raise HTTPException(422, "name and document required")
        actor, is_admin = _project_access(request)
        return _safe(
            lambda: _run_project_call(
                lambda: import_project(name, document, owner=actor, actor=actor, is_admin=is_admin)
            )
        )

    @router.get("/api/graph/models")
    def api_graph_models() -> Any:
        return _safe(graph_available_models)

    @router.post("/api/graph/population")
    def api_create_population(data: dict[str, Any]) -> Any:
        return _safe(
            lambda: create_population(
                **{
                    k: v
                    for k, v in data.items()
                    if k in ("label", "model", "count", "neuron_type", "x", "y", "params", "drive")
                }
            )
        )

    @router.post("/api/graph/projection")
    def api_create_projection(data: dict[str, Any]) -> Any:
        return _safe(
            lambda: create_projection(
                **{
                    k: v
                    for k, v in data.items()
                    if k in ("source_id", "target_id", "weight", "delay", "probability", "rule")
                }
            )
        )

    @router.get("/api/graph/models/{name}")
    def api_graph_model_contract(name: str) -> Any:
        """Return what a population of one model may be given, and what it may not.

        The canvas has to let a user change a model's parameters, and it cannot
        do that honestly from a list of names: which constructor fields are
        numerically overridable, their kind and default, and the reason each
        other field is not an input are decided here. A browser that guessed
        would be a second implementation of the run contract, free to drift
        from the one that validates the graph.
        """
        return _safe(
            lambda: (
                population_model_contract(name)
                or (_ for _ in ()).throw(
                    HTTPException(404, f"Model '{name}' cannot form a population")
                )
            )
        )

    @router.post("/api/graph/validate")
    def api_validate_graph(data: dict[str, Any]) -> Any:
        """Report every validation failure, each with the field it belongs to.

        ``errors`` is the flat list of messages this route has always
        answered. ``issues`` adds the request field each message came from —
        ``projections[2].delay``, ``populations[0].params.tau`` — because an
        editor that cannot say *which* projection a message is about leaves the
        reader to find it by reading all of them.
        """
        issues = graph_issues(data)
        return {
            "errors": [issue.message for issue in issues],
            "issues": [{"field": issue.field, "message": issue.message} for issue in issues],
            "valid": not issues,
        }

    @router.post("/api/graph/simulate")
    def api_simulate_graph(data: dict[str, Any]) -> Any:
        """Run a graph; validation failures are a 200 with ``success: false``.

        A resolved graph that fails while running (a raising neuron step or a
        non-finite final state) answers 422 with the path-free failure detail.
        """

        def run() -> Any:
            try:
                return simulate_graph(data)
            except GraphExecutionFailure as exc:
                raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None

        return _safe(run)

    @router.post("/api/graph/notebook")
    def api_graph_notebook(data: dict[str, Any]) -> Any:
        """Return a tutorial notebook that rebuilds the graph with the public API.

        The graph is run once; its spike and connectivity digests are sealed
        into the notebook, whose last cell compares them with its own run. A
        graph that does not validate answers 422 with every message.
        """

        def run() -> dict[str, Any]:
            issues, spec = analyse_graph(data)
            if spec is None:
                raise HTTPException(
                    status_code=422, detail={"errors": [issue.message for issue in issues]}
                )
            try:
                return network_notebook(spec)
            except GraphExecutionFailure as exc:
                raise HTTPException(status_code=422, detail=exc.to_public_detail()) from None

        return _safe(run)

    @router.post("/api/graph/export-nir")
    def api_export_nir(data: dict[str, Any]) -> Any:
        """Write a graph as NIR when the installed Studio NIR runtime is available."""

        def run() -> dict[str, object]:
            require_studio_nir()
            try:
                return graph_to_nir_file(data).to_public_dict()
            except (GraphRejected, NIRMappingRefused) as exc:
                raise HTTPException(status_code=422, detail={"reason": str(exc)}) from None

        return _safe(run)

    @router.post("/api/graph/import-nir")
    def api_import_nir(data: dict[str, Any]) -> Any:
        """Read NIR or a legacy Studio envelope, with caller-safe parsing refusals.

        A worker process reads the NIR file and hands back the finished graph, so that
        a damaged file cannot end the service.
        Explicit domain refusals retain their messages. Other envelope parsing
        failures receive a fixed HTTP 422 reason without exception text.
        """

        def run() -> dict[str, Any]:
            try:
                if "content_base64" in data:
                    require_studio_nir()
                    return _import_nir_upload(context, data["content_base64"])
                try:
                    renames: list[str] = []
                    graph = envelope_to_graph(data, notes=renames)
                except (LookupError, TypeError, ValueError, AttributeError) as exc:
                    # Keep the original HTTP type-error response for older clients.
                    if isinstance(exc, GraphEnvelopeRefusal) and not isinstance(
                        exc, GraphEnvelopeFormatTypeError
                    ):
                        raise
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "reason": "a required graph field is missing or has the wrong JSON type"
                        },
                    ) from None
                return {
                    "graph": graph,
                    "origin": "studio-envelope",
                    "notes": [
                        "read as a Studio graph envelope (JSON), not as NIR; export again to "
                        "obtain a real NIR file",
                        *renames,
                    ],
                }
            except (GraphRejected, GraphEnvelopeRefusal, NIRMappingRefused) as exc:
                raise HTTPException(status_code=422, detail={"reason": str(exc)}) from None

        return _safe(run)

    return router
