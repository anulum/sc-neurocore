# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio routes for parameter fitting

"""Fit a model's parameters to recordings, and replay an exported fit.

The model is a catalogue model's canonical schema or a Universal DSL model sent
with the request (a candidate's). The request states the domains, the fixed
parameters and a cohort already split into training and hold-out recordings;
see :mod:`sc_neurocore.fitting`. Compatibility fits run synchronously, so their size is
bounded before it starts: the number of model steps the optimiser can take is
estimated from the domains, the population, the generations and the training
recordings, and a larger fit is refused with that estimate rather than cut
short.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from sc_neurocore.fitting.refusals import LaboratoryRefusal
from sc_neurocore.fitting.problem import FitProblem
from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.evidence_receipt import is_sha256_hex

MAX_SYNC_FIT_STEPS = 3_000_000
"""Most model steps a synchronous fit may take, estimated before it starts."""


class DomainBody(BaseModel):
    """One fitted parameter's search domain."""

    model_config = ConfigDict(extra="forbid")

    name: str
    low: float
    high: float
    scale: Literal["linear", "log"] = "linear"


class ConstraintBody(BaseModel):
    """A bounded linear combination of named parameter values."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str
    coefficients: dict[str, float]
    low: float
    high: float


class RecordingBody(BaseModel):
    """One stimulus and the observed response."""

    model_config = ConfigDict(extra="forbid")

    name: str
    current: list[float]
    observed: list[float]
    group: str | None = None


class FitRequest(BaseModel):
    """A fit: the model, what to fit, and the split cohort."""

    model_config = ConfigDict(extra="forbid")

    catalogue_model: str | None = None
    schema_document: dict[str, Any] | None = Field(default=None, alias="schema")
    observable: str
    domains: list[DomainBody]
    fixed: dict[str, float] = Field(default_factory=dict)
    constraints: list[ConstraintBody] = Field(default_factory=list)
    train: list[RecordingBody]
    holdout: list[RecordingBody]
    seed: int = Field(default=0, ge=0, le=2**32 - 1, strict=True)
    generations: int = Field(default=40, ge=1, le=500)
    population: int = Field(default=12, ge=4, le=100)


class ReplayRequest(BaseModel):
    """An exported fit result."""

    model_config = ConfigDict(extra="forbid")

    result: dict[str, Any]


def estimated_fit_steps(request: FitRequest) -> int:
    """Projected model steps for admission, not a hard execution-time guarantee.

    Differential evolution evaluates ``population x parameters`` members per
    generation, plus the initial population; the local polish and the
    identifiability differences add a few evaluations per parameter, counted
    here as one more generation.
    """
    members = request.population * max(1, len(request.domains))
    evaluations = members * (request.generations + 2)
    return evaluations * sum(len(recording.current) for recording in request.train)


def _schema(request: FitRequest) -> dict[str, Any]:
    if (request.catalogue_model is None) == (request.schema_document is None):
        raise LaboratoryRefusal("name a catalogue model or send a schema, not both and not neither")
    if request.schema_document is not None:
        return request.schema_document
    from sc_neurocore.neurons.model_identity import ModelIdentityError, schema_for_class
    from sc_neurocore.neurons.universal_dsl import load_schema

    try:
        return load_schema(schema_for_class(str(request.catalogue_model)))
    except (ModelIdentityError, FileNotFoundError) as exc:
        raise LaboratoryRefusal(
            f"{request.catalogue_model} has no canonical schema to fit"
        ) from exc


MALFORMED_DOCUMENT = "a required field is missing or has the wrong JSON type"
"""Caller-safe refusal for a structural fault in a submitted document."""

MALFORMED_DOCUMENT_ERRORS: tuple[type[Exception], ...] = (LookupError, TypeError, AttributeError)
"""Faults raised while reading a caller's document; their text names keys or Python types."""

LABORATORY_REQUEST_ERRORS: tuple[type[Exception], ...] = (*MALFORMED_DOCUMENT_ERRORS, ValueError)
"""Every fault a laboratory route refuses with HTTP 422 instead of a server error."""


def refusal_message(exc: Exception) -> str:
    """Return the text a refused laboratory request may show its caller.

    Parameters
    ----------
    exc : Exception
        The exception that stopped the request.

    Returns
    -------
    str
        The deliberate message of a ``LaboratoryRefusal``, or
        :data:`MALFORMED_DOCUMENT` for every other exception, including
        generated conversion and Pydantic validation errors.
    """
    if isinstance(exc, LaboratoryRefusal):
        return str(exc)
    return MALFORMED_DOCUMENT


def _refuse(message: str) -> HTTPException:
    return HTTPException(status_code=422, detail={"reason": "invalid_fit", "message": message})


def fit_problem(request: FitRequest) -> FitProblem:
    """Validate a request into the replayable scientific fitting problem."""
    from sc_neurocore.fitting import FitProblem, ParameterDomain, Recording
    from sc_neurocore.fitting.constraints import constraints_from_dict

    return FitProblem(
        schema=_schema(request),
        constraints=constraints_from_dict([c.model_dump() for c in request.constraints]),
        observable=request.observable,
        domains=tuple(
            ParameterDomain(domain.name, domain.low, domain.high, domain.scale)
            for domain in request.domains
        ),
        fixed=dict(request.fixed),
        train=tuple(
            Recording(item.name, tuple(item.current), tuple(item.observed), item.group)
            for item in request.train
        ),
        holdout=tuple(
            Recording(item.name, tuple(item.current), tuple(item.observed), item.group)
            for item in request.holdout
        ),
        seed=request.seed,
    )


def fit_replay_request(result: dict[str, Any]) -> FitRequest:
    """Validate the fit replay request and its expected result digest.

    Parameters
    ----------
    result : dict[str, Any]
        The exported problem, optimiser provenance and result digest.

    Returns
    -------
    FitRequest
        The scientific input used to calculate the replay's admission budget.

    Raises
    ------
    LaboratoryRefusal
        If the exported result digest is absent or malformed.
    """
    from sc_neurocore.fitting.problem import problem_from_dict

    fields = problem_from_dict(result["problem"]).to_public_dict()
    fields.pop("schema_version")
    request = FitRequest.model_validate(
        {
            **fields,
            "generations": result["provenance"]["generations"],
            "population": result["provenance"]["population"],
        }
    )
    if not is_sha256_hex(result.get("result_sha256")):
        raise LaboratoryRefusal(
            "fit replay requires the exported result_sha256 as a lowercase SHA-256 digest"
        )
    return request


def build_fits_router(context: StudioApiContext) -> APIRouter:
    """Build the parameter-fitting router.

    Parameters
    ----------
    context : StudioApiContext
        Shared runtime state, including the existing background process manager.

    Returns
    -------
    APIRouter
        The routes.
    """
    router = APIRouter()

    @router.post("/api/fits")
    def api_fit(request: FitRequest) -> dict[str, Any]:
        """Fit the model to the training recordings and validate on the hold-out ones."""
        from sc_neurocore.fitting import fit_parameters

        steps = estimated_fit_steps(request)
        if steps > MAX_SYNC_FIT_STEPS:
            raise HTTPException(
                status_code=422,
                detail={
                    "reason": "fit_too_large",
                    "message": (
                        f"the fit may take {steps} model steps; a synchronous fit takes at most "
                        f"{MAX_SYNC_FIT_STEPS}. Fewer generations, a smaller population or "
                        "shorter recordings bring it within the bound."
                    ),
                    "estimated_steps": steps,
                    "max_steps": MAX_SYNC_FIT_STEPS,
                },
            )
        try:
            problem = fit_problem(request)
        except LABORATORY_REQUEST_ERRORS as exc:
            raise _refuse(refusal_message(exc)) from exc
        try:
            return fit_parameters(
                problem, generations=request.generations, population=request.population
            )
        except ValueError as exc:
            raise _refuse(refusal_message(exc)) from exc

    @router.post("/api/fits/replay")
    def api_fit_replay(request: ReplayRequest) -> dict[str, Any]:
        """Run an exported fit again and say whether it reproduced."""
        from sc_neurocore.fitting import replay_fit

        try:
            replay_request = fit_replay_request(request.result)
            if estimated_fit_steps(replay_request) > MAX_SYNC_FIT_STEPS:
                raise LaboratoryRefusal(
                    "replay exceeds the synchronous estimate budget; use /api/fits/replay/jobs"
                )
            return replay_fit(request.result)
        except LABORATORY_REQUEST_ERRORS as exc:
            raise _refuse(f"the result cannot be replayed: {refusal_message(exc)}") from exc

    from sc_neurocore.studio.api.fit_jobs import build_fit_jobs_router

    router.include_router(build_fit_jobs_router(context))
    return router


__all__ = [
    "FitRequest",
    "LABORATORY_REQUEST_ERRORS",
    "MALFORMED_DOCUMENT",
    "MALFORMED_DOCUMENT_ERRORS",
    "MAX_SYNC_FIT_STEPS",
    "ReplayRequest",
    "build_fits_router",
    "estimated_fit_steps",
    "refusal_message",
]
