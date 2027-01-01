# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Asynchronous Studio analysis job validation and execution

"""Validate and execute heavy analysis jobs off the HTTP request thread."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import ValidationError

from sc_neurocore.neurons.equation_refusals import EquationRefusal
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.analysis import HeatmapRefused
from sc_neurocore.studio.api.analysis_guards import (
    SweepRequest,
    heatmap_cost_factors,
    require_first_steps,
    run_bifurcation_analysis,
    run_fi_curve_analysis,
    run_frequency_response_analysis,
    run_heatmap_analysis,
    run_sensitivity_analysis,
    validate_parameter_sweep_trial,
)
from sc_neurocore.studio.api.schemas import (
    AnalysisJobRequest,
    BifurcationRequest,
    FICurveRequest,
    FreqResponseRequest,
    HeatmapRequest,
    ModelSimulateRequest,
    SensitivityRequest,
    SimulateRequest,
)
from sc_neurocore.studio.experiment_spec import (
    JOB_MAX_STEPS,
    ExperimentRejected,
    replay_without_a_draw,
    require_first_step,
    resolve_experiment,
    run_experiment,
    validate_analysis_trial,
    validate_simulation_admission,
)
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.evidence_receipt import attach_evidence_receipt
from sc_neurocore.studio.evidence_scope import simulation_scope
from sc_neurocore.studio.simulation_manifest import build_simulation_run_manifest
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobRejected
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    ANALYSIS_INPUT_REFUSED,
    ANALYSIS_RUN_FAILED,
    HEATMAP_INCOMPLETE_MESSAGE,
    WorkerRunRefused,
)
from sc_neurocore.studio.platform.requested_jobs import ANALYSIS_TASK_MARK, LOCAL_OWNER
from sc_neurocore.studio.platform.studio_job_service import StudioJobService
from sc_neurocore.studio.request_faults import first_fault

AnalysisKind = Literal[
    "fi_curve", "frequency_response", "bifurcation", "heatmap", "sensitivity", "simulate"
]
_SWEEP_REQUESTS: dict[str, type[SweepRequest]] = {
    "fi_curve": FICurveRequest,
    "frequency_response": FreqResponseRequest,
    "bifurcation": BifurcationRequest,
    "heatmap": HeatmapRequest,
    "sensitivity": SensitivityRequest,
}


class AnalysisJobValidationError(ValueError):
    """Raised when an analysis job request payload is invalid.

    Parameters
    ----------
    code : str
        Stable code of the refusal, which is also the text of the exception.
    model : str | None, default=None
        The model that the refusal is about.
    field : str | None, default=None
        The refused field of the payload.
    reason : str | None, default=None
        Authored explanation, as the direct route of the analysis gives it.
    """

    def __init__(
        self,
        code: str,
        *,
        model: str | None = None,
        field: str | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.model = model
        self.field = field
        self.reason = reason

    def to_public_detail(self) -> dict[str, str]:
        """Return the path-free code with every part of the reason that is known."""
        parts = {"model": self.model, "field": self.field, "reason": self.reason}
        return {"error": self.code, **{name: text for name, text in parts.items() if text}}


def _explained(refusal: Exception) -> dict[str, str | None]:
    """Return the model, the field and the reason of a refused payload."""
    if isinstance(refusal, ValidationError):
        field, reason = first_fault(refusal)
        return {"field": field, "reason": reason}
    if isinstance(refusal, ModelInputError):
        return {"model": refusal.model, "field": refusal.field, "reason": refusal.reason}
    if isinstance(refusal, ModelSimulationFailure):
        return {"model": refusal.model, "reason": refusal.diagnostic}
    return {"reason": str(refusal)}


def validate_analysis_job_request(
    req: AnalysisJobRequest,
) -> tuple[AnalysisKind, dict[str, Any], int, float, float]:
    """Validate the job request and return kind, payload dump, and cost hints.

    Parameters
    ----------
    req : AnalysisJobRequest
        The request.

    Returns
    -------
    tuple[AnalysisKind, dict[str, Any], int, float, float]
        ``(analysis, payload_dump, projected_simulations, duration_ms, dt_ms)``.

    Raises
    ------
    AnalysisJobValidationError
        When the payload does not match the selected analysis schema.

    Notes
    -----
    A called function raises ``ExperimentRejected`` when a trial cannot run on the selected source
    or conflicts with a seed axis.
    """
    analysis = req.analysis
    try:
        if analysis == "simulate":
            body: SimulateRequest | ModelSimulateRequest = (
                SimulateRequest.model_validate(req.payload)
                if "equations" in req.payload
                else ModelSimulateRequest.model_validate(req.payload)
            )
            sim_payload = body.model_dump()
            duration, dt = validate_simulation_admission(sim_payload, max_steps=JOB_MAX_STEPS)
            return analysis, sim_payload, 1, duration, dt
        if analysis == "fi_curve":
            fi_body = FICurveRequest.model_validate(req.payload)
            fi_payload = fi_body.model_dump()
            validate_analysis_trial(fi_payload)
            return analysis, fi_payload, fi_body.i_steps, fi_body.duration, fi_body.dt
        if analysis == "frequency_response":
            freq_body = FreqResponseRequest.model_validate(req.payload)
            freq_payload = freq_body.model_dump()
            validate_analysis_trial(freq_payload)
            return analysis, freq_payload, freq_body.n_freqs, freq_body.duration, freq_body.dt
        if analysis == "bifurcation":
            bif_body = BifurcationRequest.model_validate(req.payload)
            bif_payload = bif_body.model_dump()
            if not validate_parameter_sweep_trial(bif_payload, bif_body.sweep_param):
                validate_analysis_trial(bif_payload)
            return (
                analysis,
                bif_payload,
                bif_body.sweep_steps,
                bif_body.duration,
                bif_body.dt,
            )
        if analysis == "heatmap":
            heat_body = HeatmapRequest.model_validate(req.payload)
            heat_payload = heat_body.model_dump()
            if not validate_parameter_sweep_trial(
                heat_payload, heat_body.param_x, heat_body.param_y
            ):
                validate_analysis_trial(heat_payload)
            return (
                analysis,
                heat_payload,
                heat_body.x_steps * heat_body.y_steps,
                heat_body.duration,
                heatmap_cost_factors(heat_payload).dt,
            )
        sens_body = SensitivityRequest.model_validate(req.payload)
        sens_payload = sens_body.model_dump()
        validate_analysis_trial(sens_payload)
        return (
            analysis,
            sens_payload,
            1 + 2 * len(sens_body.perturbation_parameters()),
            sens_body.duration,
            sens_body.dt,
        )
    except (ModelInputError, ValidationError) as exc:
        raise AnalysisJobValidationError("invalid_analysis_payload", **_explained(exc)) from exc


def require_analysis_starts(analysis: AnalysisKind, payload_dump: dict[str, Any]) -> None:
    """Refuse an analysis whose runs fail before or in their first step.

    A worker reports a refusal only by a sentence of its fixed vocabulary, so the refusals
    that the inputs alone decide are found here, before a job is admitted. The seed of a fresh
    trial is drawn by the worker alone, so the steps replay the default seed of the model or
    the least seed of one that has no default.

    Parameters
    ----------
    analysis : AnalysisKind
        The kind of the analysis.
    payload_dump : dict[str, Any]
        The validated payload.

    Raises
    ------
    AnalysisJobValidationError
        A run refuses its inputs, with the reason that the direct route gives.
    """
    replay = replay_without_a_draw(payload_dump)
    try:
        if analysis == "simulate":
            require_first_step(resolve_experiment(replay, max_steps=JOB_MAX_STEPS))
        else:
            require_first_steps(
                _SWEEP_REQUESTS[analysis].model_validate(replay), max_steps=JOB_MAX_STEPS
            )
    except (EquationRefusal, HeatmapRefused, ModelInputError, ModelSimulationFailure) as refusal:
        raise AnalysisJobValidationError(
            "invalid_analysis_payload", **_explained(refusal)
        ) from refusal


def run_analysis_job_task(
    analysis: AnalysisKind,
    payload_dump: dict[str, Any],
    _job_context: StudioJobContext,
) -> dict[str, object]:
    """Execute one validated analysis payload and return a public result dict.

    Parameters
    ----------
    analysis : AnalysisKind
        The kind of the analysis.
    payload_dump : dict[str, Any]
        The validated payload.
    _job_context : StudioJobContext
        Context of the worker, which no analysis needs.

    Returns
    -------
    dict[str, object]
        The result as the direct route gives it.

    Raises
    ------
    WorkerRunRefused
        A run refuses its inputs or cannot compute a finite result. The caller reads a
        sentence that says which; the diagnostic stays in custody.
    """
    try:
        return _run_analysis(analysis, payload_dump)
    except (EquationRefusal, ExperimentRejected, ModelInputError) as refusal:
        raise WorkerRunRefused(ANALYSIS_INPUT_REFUSED, diagnostic=str(refusal)) from refusal
    except ModelSimulationFailure as failure:
        raise WorkerRunRefused(ANALYSIS_RUN_FAILED, diagnostic=str(failure)) from failure


def _run_analysis(analysis: AnalysisKind, payload_dump: dict[str, Any]) -> dict[str, object]:
    """Run the selected analysis up to the step limit of a job."""
    if analysis == "simulate":
        spec = resolve_experiment(payload_dump, max_steps=JOB_MAX_STEPS)
        result = run_experiment(spec)
        result["cache"] = {"hit": False, "key": spec.experiment_sha256}
        result["run_metadata"] = build_simulation_run_manifest(
            source=spec.source,
            request_payload=payload_dump,
            result_payload=result,
        ).to_public_dict()
        return attach_evidence_receipt(
            result,
            lane="simulation",
            status="completed",
            binding="produced",
            scope=simulation_scope(result),
        )
    if analysis == "fi_curve":
        return run_fi_curve_analysis(
            FICurveRequest.model_validate(payload_dump), max_steps=JOB_MAX_STEPS
        )
    if analysis == "frequency_response":
        return run_frequency_response_analysis(
            FreqResponseRequest.model_validate(payload_dump), max_steps=JOB_MAX_STEPS
        )
    if analysis == "bifurcation":
        return run_bifurcation_analysis(
            BifurcationRequest.model_validate(payload_dump), max_steps=JOB_MAX_STEPS
        )
    if analysis == "heatmap":
        try:
            return dict(
                run_heatmap_analysis(
                    HeatmapRequest.model_validate(payload_dump).model_dump(),
                    max_steps=JOB_MAX_STEPS,
                )
            )
        except HeatmapRefused as refusal:
            raise AuthoredRefusal(HEATMAP_INCOMPLETE_MESSAGE) from refusal
    return run_sensitivity_analysis(
        SensitivityRequest.model_validate(payload_dump), max_steps=JOB_MAX_STEPS
    )


def execute_analysis_process_task(
    job_context: StudioJobContext, payload: Mapping[str, object]
) -> dict[str, object]:
    """Validate a named worker request and run the existing analysis implementation.

    Parameters
    ----------
    job_context : StudioJobContext
        Context supplied by the registered process worker, never serialised.
    payload : Mapping[str, object]
        JSON object with ``analysis``, ``payload`` and ``parameter_order``.
        The explicit parameter-name sequence preserves stable sensitivity
        ordering across transports that sort JSON object keys.

    Returns
    -------
    dict[str, object]
        Existing public analysis result, including its evidence metadata.

    Raises
    ------
    AnalysisJobValidationError
        If the request does not have the form of its kind.

    Notes
    -----
    A called function raises ``ValueError``: the envelope or selected analysis payload is invalid.
    """
    if set(payload) != {"analysis", "payload", "parameter_order"}:
        raise AnalysisJobValidationError("invalid_analysis_payload")
    request = AnalysisJobRequest.model_validate(
        {"analysis": payload["analysis"], "payload": payload["payload"]}
    )
    analysis, normalized, _, _, _ = validate_analysis_job_request(request)
    order = payload["parameter_order"]
    params = normalized.get("params") or {}
    if (
        not isinstance(order, list)
        or not all(isinstance(name, str) for name in order)
        or len(order) != len(params)
        or set(order) != set(params)
    ):
        raise AnalysisJobValidationError("invalid_analysis_payload")
    if params:
        normalized["params"] = {name: params[name] for name in order}
    return run_analysis_job_task(analysis, normalized, job_context)


def submit_analysis_job(
    job_manager: StudioJobService,
    req: AnalysisJobRequest,
    *,
    owner: str = LOCAL_OWNER,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Validate and submit one analysis job; return the public job receipt.

    Parameters
    ----------
    job_manager : StudioJobService
        Existing job admission and custody owner.
    req : AnalysisJobRequest
        Scientific analysis request, validated before admission.
    owner : str, default=LOCAL_OWNER
        Who asked for the job and may follow it; the local owner without an identity.
    request_id : str | None, default=None
        Middleware-normalized HTTP trace, if submitted through an HTTP route.
        This is neither an identity assertion nor an idempotency key.

    Returns
    -------
    dict[str, Any]
        Public receipt and projected analysis work with status route.

    Raises
    ------
    AnalysisJobValidationError
        The analysis input is invalid or job admission refuses the work.
    StudioJobQueueFull
        Every job slot and queue place is taken; the request itself is valid.
    """
    analysis, payload_dump, sim_count, duration, dt = validate_analysis_job_request(req)
    require_analysis_starts(analysis, payload_dump)

    try:
        record = job_manager.submit_process_task(
            kind="analysis",
            owner=owner,
            request_id=request_id,
            task_path="sc_neurocore.studio.api.analysis_jobs:execute_analysis_process_task",
            payload={
                "analysis": analysis,
                "payload": payload_dump,
                "parameter_order": list(payload_dump.get("params") or {}),
            },
            admission={ANALYSIS_TASK_MARK: analysis},
        )
    except StudioJobQueueFull:
        raise
    except StudioJobRejected as exc:
        raise AnalysisJobValidationError("analysis_job_rejected") from exc
    return {
        "analysis": analysis,
        "execution_mode": "async_job",
        "job": record.to_public_dict(),
        "job_id": record.job_id,
        "projected_simulations": sim_count,
        "schema_version": "studio.analysis.job.v1",
        "status_route": f"/api/analysis/jobs/{record.job_id}",
        "duration_ms": duration,
        "dt_ms": dt,
    }
