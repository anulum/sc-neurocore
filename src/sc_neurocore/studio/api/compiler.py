# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio compiler routes

"""Adapt equation, NIR, and intermediate-representation compiler capabilities."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.api.common import _safe
from sc_neurocore.studio.api.compiler_result import (
    decode_equation_ir_response,
    decode_nir_compile_response,
)
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.api.schemas import (
    CompileRequest,
    DirectCompileRequest,
    ModelCompileRequest,
    ModelCosimRequest,
)
from sc_neurocore.studio.compiler import (
    emit_sv_from_equation,
)
from sc_neurocore.studio.equation_ir import IROperation
from sc_neurocore.studio.equation_ir_schema import (
    EquationIREmitRequest,
    EquationIRRequest,
    EquationIRTextRequest,
)
from sc_neurocore.studio.model_catalogue import get_model_detail
from sc_neurocore.studio.model_compile_configuration import resolve_model_compile_configuration
from sc_neurocore.studio.model_cosim import refuse_cosim_request
from sc_neurocore.studio.nir_compile import validate_nir_upload
from sc_neurocore.studio.nir_dependency import require_studio_nir
from sc_neurocore.studio.platform.compile_process import (
    COMPILE_PROCESS_TASK,
    compile_equation_payload,
)
from sc_neurocore.studio.platform.equation_ir_process import (
    EQUATION_IR_PROCESS_TASK,
)
from sc_neurocore.studio.platform.model_compile_process import MODEL_COMPILE_PROCESS_TASK
from sc_neurocore.studio.platform.model_cosim_process import MODEL_COSIM_PROCESS_TASK
from sc_neurocore.studio.platform.nir_compile_process import NIR_COMPILE_PROCESS_TASK


def refuse_before_admission(payload: dict[str, Any]) -> None:
    """Answer a model compile the compiler would refuse with its reason, before any job runs.

    The worker resolves the same request and refuses it the same way, but a
    failed job is answered HTTP 500 "studio_job_failed", so a caller could not
    tell a wrong parameter from a server fault. An authored refusal here is
    the caller's input: HTTP 422 with its text. Anything else the resolver
    raises is a fault in the server's own compile configuration or code, not
    the caller's input. It is
    left to the job, which meets it again and records it as before; it must
    not reach the request boundary, which would answer a ``KeyError`` or a
    ``TypeError`` 422 "Invalid input", as if the caller had sent it.

    Parameters
    ----------
    payload : dict[str, Any]
        The request as the worker receives it.

    Raises
    ------
    HTTPException
        HTTP 422 carrying the refusal's text.
    """
    try:
        resolve_model_compile_configuration(payload, detail_getter=get_model_detail)
    except AuthoredRefusal as refusal:
        raise HTTPException(status_code=422, detail=str(refusal)) from None
    except Exception:
        return


def cosim_integrators_of(model_name: str) -> list[str]:
    """Return the integrators a catalogue model offers for co-simulation.

    Parameters
    ----------
    model_name : str
        A model the compile has resolved, so the catalogue knows it.

    Returns
    -------
    list[str]
        Its compile configuration's ``cosim_integrators``.

    Raises
    ------
    LookupError
        If the model has left the catalogue since it was compiled.
    """
    detail = get_model_detail(model_name)
    if detail is None:
        # Named invariant (owner ruling 2026-12-18): get_model_detail returns None only for a
        # name outside the static MODEL_MODULES, and the compile route calls this only after
        # resolve_model_compile_configuration found the same name through the same function.
        raise LookupError(  # pragma: no cover - named invariant
            f"Studio model {model_name!r} left the catalogue after its compile resolved."
        )
    return [str(integrator) for integrator in detail["compile_configuration"]["cosim_integrators"]]


def refuse_cosim_before_admission(payload: dict[str, Any]) -> None:
    """Answer a co-simulation the Studio would not run with its reason, before any job runs.

    It refuses what the compile would refuse, as :func:`refuse_before_admission`
    does, and then what the co-simulation would: an integrator the model offers
    no bit-exact path for, and a current its Q-format cannot hold
    (:func:`~sc_neurocore.studio.model_cosim.refuse_cosim_request`). A failed
    job is answered HTTP 500 "studio_job_failed", so without this check a caller
    could not tell either from a server fault. An authored refusal is the
    caller's input: HTTP 422 with its text. Anything else is left to the job.

    Parameters
    ----------
    payload : dict[str, Any]
        The request as the worker receives it.

    Raises
    ------
    HTTPException
        HTTP 422 carrying the refusal's text.
    """
    try:
        configuration = resolve_model_compile_configuration(payload, detail_getter=get_model_detail)
        refuse_cosim_request(
            configuration,
            current=float(payload["current"]),
            cosim_integrators=cosim_integrators_of(configuration.model_name),
        )
    except AuthoredRefusal as refusal:
        raise HTTPException(status_code=422, detail=str(refusal)) from None
    except Exception:
        return


def refuse_equations_before_admission(request: CompileRequest) -> None:
    """Answer an equation compile the compiler would refuse with its reason, before any job runs.

    The check runs the compile task's own :func:`compile_equation_payload` on the
    payload the job is given: the parse of the equations, threshold and reset,
    and the RTL emitter. A failed job is answered HTTP 500 "studio_job_failed",
    and a worker's text never crosses the process boundary as authored, so the
    refusal is computed here, in the API process. An authored refusal is the
    caller's input: HTTP 422 with its text. Anything else is left to the job,
    as in :func:`refuse_before_admission`. The shared compile bounds its work
    before the emitter runs (:mod:`sc_neurocore.studio.compile_work_bound`), as
    ``/api/ir/emit-sv-direct``, which also emits in this process, does.

    Parameters
    ----------
    request : CompileRequest
        The request as the route receives it.

    Raises
    ------
    HTTPException
        HTTP 422 carrying the refusal's text.
    """
    try:
        compile_equation_payload(request.model_dump())
    except AuthoredRefusal as refusal:
        raise HTTPException(status_code=422, detail=str(refusal)) from None
    except Exception:
        return


def build_compiler_router(context: StudioApiContext) -> APIRouter:
    """Build the compiler router over shared Studio runtime state.

    Routes are registered in this order: the equation compile, the model compile
    and co-simulation, the NIR compile, then the equation IR routes.

    Parameters
    ----------
    context : StudioApiContext
        Shared Studio runtime state, with its process-job runner.

    Returns
    -------
    APIRouter
        The router serving every compiler route.
    """
    router = APIRouter()
    _add_equation_compile_route(router, context)
    _add_model_routes(router, context)
    _add_nir_route(router, context)
    _add_equation_ir_routes(router, context)
    return router


def _add_equation_compile_route(router: APIRouter, context: StudioApiContext) -> None:
    """Register ``POST /api/compile``, refused before admission when the compiler would refuse it."""

    @router.post("/api/compile")
    def api_compile(req: CompileRequest) -> Any:
        refuse_equations_before_admission(req)
        return _safe(
            lambda: context.run_studio_process_job_sync(
                kind="compiler",
                owner="studio-compiler",
                task_path=COMPILE_PROCESS_TASK,
                payload=req.model_dump(),
            )
        )


def _add_model_routes(router: APIRouter, context: StudioApiContext) -> None:
    """Register the catalogue-model compile and co-simulation routes."""

    def run_model_job(
        owner: str,
        task_path: str,
        payload: dict[str, Any],
        refuse: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        """Refuse a request the Studio would refuse, then run the model job."""
        refuse(payload)
        return context.run_studio_process_job_sync(
            kind="compiler", owner=owner, task_path=task_path, payload=payload
        )

    @router.post("/api/models/compile")
    def api_model_compile(req: ModelCompileRequest) -> Any:
        return _safe(
            lambda: run_model_job(
                "studio-model-compiler",
                MODEL_COMPILE_PROCESS_TASK,
                req.model_dump(),
                refuse_before_admission,
            )
        )

    @router.post("/api/models/cosim")
    def api_model_cosim(req: ModelCosimRequest) -> Any:
        return _safe(
            lambda: run_model_job(
                "studio-model-cosim",
                MODEL_COSIM_PROCESS_TASK,
                req.model_dump(),
                refuse_cosim_before_admission,
            )
        )


def _add_nir_route(router: APIRouter, context: StudioApiContext) -> None:
    """Register ``POST /api/nir/compile`` with pre-admission checks and isolated execution."""

    @router.post("/api/nir/compile")
    async def api_nir_compile(
        request: Request,
        module_name: str = Query("sc_nir_network"),
        source_kind: str = Query("lfsr"),
    ) -> Any:
        """Admit a valid NIR upload only after verifying the Studio NIR prerequisite."""
        await run_in_threadpool(_safe, require_studio_nir)
        data = await request.body()
        try:
            kind = validate_nir_upload(data, module_name=module_name, source_kind=source_kind)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        payload: dict[str, Any] = {
            "module_name": module_name,
            "nir_bytes_b64": base64.b64encode(data).decode("ascii"),
            "source_kind": kind,
        }
        return await run_in_threadpool(
            _safe,
            lambda: decode_nir_compile_response(
                context.run_studio_process_job_sync(
                    kind="compiler",
                    owner="studio-nir-compiler",
                    task_path=NIR_COMPILE_PROCESS_TASK,
                    payload=payload,
                )
            ),
        )


def _add_equation_ir_routes(router: APIRouter, context: StudioApiContext) -> None:
    """Register the equation IR routes and the direct SystemVerilog emitter."""

    def run_equation_ir(operation: IROperation, request: BaseModel) -> dict[str, Any]:
        """Validate the bounded worker outcome and retain its exact job receipt."""
        response = context.run_studio_process_job_sync(
            kind="compiler",
            owner="studio-equation-ir",
            task_path=EQUATION_IR_PROCESS_TASK,
            payload={"operation": operation, "request": request.model_dump(mode="json")},
            include_job_receipt=True,
        )
        return decode_equation_ir_response(response)

    @router.post("/api/ir/build")
    def api_ir_build(req: EquationIRRequest) -> Any:
        return _safe(lambda: run_equation_ir("build", req))

    @router.post("/api/ir/verify")
    def api_ir_verify(req: EquationIRTextRequest) -> Any:
        return _safe(lambda: run_equation_ir("verify", req))

    @router.post("/api/ir/replay")
    def api_ir_replay(req: EquationIRTextRequest) -> Any:
        return _safe(lambda: run_equation_ir("replay", req))

    @router.post("/api/ir/emit-sv")
    def api_ir_emit_sv(req: EquationIREmitRequest) -> Any:
        return _safe(lambda: run_equation_ir("emit-sv", req))

    @router.post("/api/ir/emit-sv-direct")
    def api_ir_emit_sv_direct(req: DirectCompileRequest) -> Any:
        def emit() -> dict[str, Any]:
            try:
                return emit_sv_from_equation(
                    equations=req.equations,
                    params=req.params,
                    threshold=req.threshold,
                    reset=req.reset,
                    init=req.init,
                    module_name=req.module_name,
                    detection=req.detection,
                )
            except AuthoredRefusal as refusal:
                raise HTTPException(status_code=422, detail=str(refusal)) from None

        return _safe(emit)
