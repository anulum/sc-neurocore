# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FastAPI application factory for Visual SNN Design Studio

"""Compose the Visual SNN Studio FastAPI application from responsibility routers."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import HTTPConnection

from sc_neurocore.studio.api import build_studio_routers
from sc_neurocore.studio.api.common import (
    http_error_handler,
    job_queue_full_handler,
    request_validation_error_handler,
)
from sc_neurocore.studio.api.frontend import mount_studio_api_docs, mount_studio_frontend
from sc_neurocore.studio.api.runtime import (
    DEFAULT_STUDIO_JOB_KINDS,
    build_studio_api_context,
)
from sc_neurocore.studio.api.schemas import (
    AdaptivePrecisionAutoTuneRequest,
    AdaptivePrecisionFormalBundleRequest,
    BenchmarkContributeRequest,
    BenchmarkRunRequest,
    BifurcationRequest,
    CompareRequest,
    CompileRequest,
    DclsEvaluateRequest,
    ExperimentExportRequest,
    FICurveRequest,
    FreqResponseRequest,
    HeatmapRequest,
    ModelSimulateRequest,
    NetworkRequest,
    NullclineRequest,
    PrecisionRequest,
    PresetActionResolveRequest,
    PresetActionsExecuteAllRequest,
    PresetDefaultFlowAttestationVerifyRequest,
    PresetDefaultFlowAttestRequest,
    PresetDefaultFlowGuardedRunRequest,
    PresetDefaultFlowRunFromContractRequest,
    PresetDefaultFlowRunRequest,
    PresetDefaultFlowVerifyRequest,
    SensitivityRequest,
    SimulateRequest,
    StudioAuditQuarantineArchivePurgeRequest,
    StudioAuditQuarantineArchiveRequest,
    StudioAuditQuarantineArchiveRestoreRequest,
    StudioAuditQuarantineArchiveValidateRequest,
    StudioBrowserLoginRequest,
    StudioBrowserUserCreateRequest,
    StudioBrowserUserPasswordRotateRequest,
    StudioBrowserUserUpdateRequest,
    StudioEvidenceBundleRequest,
    StudioIdentityServiceAccountUpdateRequest,
    StudioTrainingWeightAttachRequest,
    StudioTrainingWeightLiveAttachRequest,
    StudioTrainingWeightRestoreRequest,
)
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull

__all__ = [
    "AdaptivePrecisionAutoTuneRequest",
    "AdaptivePrecisionFormalBundleRequest",
    "BenchmarkContributeRequest",
    "BenchmarkRunRequest",
    "BifurcationRequest",
    "ExperimentExportRequest",
    "CompareRequest",
    "CompileRequest",
    "DEFAULT_STUDIO_JOB_KINDS",
    "DclsEvaluateRequest",
    "FICurveRequest",
    "FreqResponseRequest",
    "HeatmapRequest",
    "ModelSimulateRequest",
    "NetworkRequest",
    "NullclineRequest",
    "PrecisionRequest",
    "PresetActionResolveRequest",
    "PresetActionsExecuteAllRequest",
    "PresetDefaultFlowAttestationVerifyRequest",
    "PresetDefaultFlowAttestRequest",
    "PresetDefaultFlowGuardedRunRequest",
    "PresetDefaultFlowRunFromContractRequest",
    "PresetDefaultFlowRunRequest",
    "PresetDefaultFlowVerifyRequest",
    "SensitivityRequest",
    "SimulateRequest",
    "StudioAuditQuarantineArchivePurgeRequest",
    "StudioAuditQuarantineArchiveRequest",
    "StudioAuditQuarantineArchiveRestoreRequest",
    "StudioAuditQuarantineArchiveValidateRequest",
    "StudioBrowserLoginRequest",
    "StudioBrowserUserCreateRequest",
    "StudioBrowserUserPasswordRotateRequest",
    "StudioBrowserUserUpdateRequest",
    "StudioEvidenceBundleRequest",
    "StudioIdentityServiceAccountUpdateRequest",
    "StudioTrainingWeightAttachRequest",
    "StudioTrainingWeightLiveAttachRequest",
    "StudioTrainingWeightRestoreRequest",
    "app",
    "create_app",
]


async def _require_declared_head(connection: HTTPConnection) -> None:
    """Allow HEAD only when the selected Studio operation declares it.

    FastAPI 0.170 can dispatch HEAD to a GET operation. The router has
    already selected the route here, including any explicit HEAD handler.
    A download, benchmark or event stream must not run to answer a request
    for headers alone. WebSocket connections have no HTTP method.
    """
    if connection.scope.get("method") == "HEAD":
        methods: set[str] = connection.scope["route"].methods
        if "HEAD" not in methods:
            raise StarletteHTTPException(405, headers={"Allow": ", ".join(sorted(methods))})


@asynccontextmanager
async def _close_job_manager_on_shutdown(application: FastAPI) -> AsyncIterator[None]:
    """Close the job manager's ledger connections when the application shuts down."""
    yield
    close = getattr(application.state.studio_job_manager, "close", None)
    if close is not None:
        close()


def create_app(runtime_settings: StudioRuntimeSettings | None = None) -> FastAPI:
    """Create and configure the Visual SNN Studio FastAPI application.

    Parameters
    ----------
    runtime_settings : StudioRuntimeSettings | None, default=None
        Optional validated runtime settings. Environment-derived settings are
        used when omitted.

    Returns
    -------
    FastAPI
        Application with security middleware and responsibility routers mounted.
    """
    application = FastAPI(
        title="SC-NeuroCore Studio",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        dependencies=[Depends(_require_declared_head)],
        lifespan=_close_job_manager_on_shutdown,
    )
    application.add_exception_handler(RequestValidationError, request_validation_error_handler)
    application.add_exception_handler(StarletteHTTPException, http_error_handler)
    application.add_exception_handler(StudioJobQueueFull, job_queue_full_handler)
    context = build_studio_api_context(application, runtime_settings)
    settings = context.settings
    if settings.deployment_profile == "development":
        mount_studio_api_docs(application, security_headers=settings.http_security_headers)
    install_studio_security_middleware(application, context)
    for router in build_studio_routers(context):
        application.include_router(router)
    mount_studio_frontend(application, app_module_file=__file__)
    return application


app: FastAPI
_default_app: FastAPI | None = None
_default_app_guard = threading.Lock()


def __getattr__(name: str) -> FastAPI:
    """Build the ASGI ``app`` lazily for servers importing the module entry point.

    Factory callers create only the application they requested. Importing the
    factory does not first initialise a second job manager or identity runtime.
    """
    if name != "app":
        raise AttributeError(name)
    global _default_app
    with _default_app_guard:
        if _default_app is None:
            _default_app = create_app()
        return _default_app
