# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio export and progress routes

"""Export rendered traces and authorise progress WebSocket streams."""

from __future__ import annotations

import threading
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.api.schemas import MODEL_RUN_ERROR_RESPONSES, ModelSimulateRequest
from sc_neurocore.studio.api.security import (
    _studio_identity_from_websocket_headers,
    _studio_request_id,
    _studio_websocket_accept_subprotocol,
)
from sc_neurocore.studio.api.simulation import run_catalogue_simulation
from sc_neurocore.studio.platform import AuditSinkError
from sc_neurocore.studio.svg_export import traces_to_svg


def build_export_router(context: StudioApiContext) -> APIRouter:
    """Build the export and progress router over shared Studio runtime state."""
    from sc_neurocore.studio.progress import (
        DEFAULT_WS_PROGRESS_MAX_CONCURRENT,
        DEFAULT_WS_PROGRESS_RECEIVE_TIMEOUT_SECONDS,
    )

    router = APIRouter()
    settings = context.settings
    studio_browser_session_manager = context.studio_browser_session_manager
    studio_decisions = context.studio_decisions
    studio_route_policies = context.studio_route_policies
    progress_semaphore = threading.Semaphore(DEFAULT_WS_PROGRESS_MAX_CONCURRENT)
    context.app.state.studio_runtime_settings = settings
    context.app.state.studio_progress_semaphore = progress_semaphore
    context.app.state.studio_progress_receive_timeout_seconds = (
        DEFAULT_WS_PROGRESS_RECEIVE_TIMEOUT_SECONDS
    )

    @router.post(
        "/api/export/svg",
        response_class=Response,
        responses={
            200: {"content": {"image/svg+xml": {"schema": {"type": "string"}}}},
            **MODEL_RUN_ERROR_RESPONSES,
        },
    )
    def export_svg(req: ModelSimulateRequest) -> Response:
        """Render the scalar trace of the catalogue experiment, and say which run it shows."""
        result = run_catalogue_simulation(req, context.analysis_budget, has_job=False)
        seed = result["experiment"]["randomness"]["seed"]
        shown = (
            f"{result['model_name']}, time step {result['dt']} ms, "
            f"{'no random input' if seed is None else f'seed {seed}'}, "
            f"experiment {result['run_metadata']['experiment_sha256']}"
        )
        svg = _safe(
            lambda: traces_to_svg(
                time=result["time"],
                states=result["states"],
                state_units={
                    variable["name"]: variable["unit"]
                    for variable in result["state_layout"]["variables"]
                },
                spike_times_ms=result["raw"]["spike_times_ms"],
                model_name=result["model_name"],
                dt=result["dt"],
                description=shown,
            )
        )
        return Response(content=svg, media_type="image/svg+xml")

    @router.websocket("/ws/progress")
    async def ws_progress(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        if origin not in settings.websocket_allowed_origins:
            await websocket.close(code=1008)
            return
        if settings.enforce_route_policies:
            websocket_request_id = _studio_request_id(
                websocket.headers.get(settings.request_id_header)
            )
            websocket_policy = studio_route_policies.policy_for("WEBSOCKET", "/ws/progress")
            identity_result = _studio_identity_from_websocket_headers(
                websocket.headers,
                authenticator=context.studio_identity_authenticator,
                session_manager=studio_browser_session_manager,
                allow_header_principal=settings.allow_header_principal,
            )
            try:
                decision = await studio_decisions.authorize(
                    websocket_policy,
                    principal=identity_result.principal,
                    route="/ws/progress",
                    request_id=websocket_request_id,
                    identity_failure_reason=identity_result.failure_reason,
                )
            except AuditSinkError:
                await websocket.close(code=1011)
                return
            if not decision.allowed:
                await websocket.close(code=1008)
                return
        await websocket.accept(subprotocol=_studio_websocket_accept_subprotocol(websocket.headers))

        from sc_neurocore.studio.progress import ws_progress_handler

        try:
            await ws_progress_handler(websocket)
        # Named invariant (owner ruling 2026-12-18): the handler catches a disconnect at
        # each receive, send and close, so none leaves it.
        except WebSocketDisconnect:  # pragma: no cover - named invariant
            pass

    return router
