# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Asynchronous Studio analysis job validation and execution

"""Validate and execute heavy analysis jobs off the HTTP request thread."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import ValidationError

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.analysis import HeatmapRefused
from sc_neurocore.studio.api.analysis_guards import (
    heatmap_cost_factors,
    run_bifurcation_analysis,
    run_fi_curve_analysis,
    run_heatmap_analysis,
    run_sensitivity_analysis,
    validate_parameter_sweep_trial,
)
from sc_neurocore.studio.api.schemas import (
    AnalysisJobRequest,
    BifurcationRequest,
    FICurveRequest,
    HeatmapRequest,
    ModelSimulateRequest,
    SensitivityRequest,
    SimulateRequest,
)
from sc_neurocore.studio.experiment_spec import (
    JOB_MAX_STEPS,
    resolve_experiment,
    run_experiment,
    validate_analysis_trial,
    validate_simulation_admission,
)
from sc_neurocore.studio.model_run_contract import ModelInputError
from sc_neurocore.studio.evidence_receipt import attach_evidence_receipt
from sc_neurocore.studio.evidence_scope import simulation_scope
from sc_neurocore.studio.simulation_manifest import build_simulation_run_manifest
from sc_neurocore.studio.platform.jobs_admission import StudioJobQueueFull
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobRejected
from sc_neurocore.studio.platform.jobs_worker_refusals import HEATMAP_INCOMPLETE_MESSAGE
from sc_neurocore.studio.platform.studio_job_service import StudioJobService

AnalysisKind = Literal["fi_curve", "bifurcation", "heatmap", "sensitivity", "simulate"]


class AnalysisJobValidationError(ValueError):
    """Raised when an analysis job request payload is invalid."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code

    def to_public_detail(self) -> dict[str, str]:
        """Return a path-free public error detail."""
        return {"error": self.code}


def validate_analysis_job_request(
    req: AnalysisJobRequest,
) -> tuple[AnalysisKind, dict[str, Any], int, float, float]:
    """Validate the job request and return kind, payload dump, and cost hints.

    Returns
    -------
    tuple
        ``(analysis, payload_dump, projected_simulations, duration_ms, dt_ms)``.

    Raises
    ------
    AnalysisJobValidationError
        When the payload does not match the selected analysis schema.
    ExperimentRejected
        When a trial cannot run on the selected source or conflicts with a seed axis.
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
        if analysis == "bifurcation":
            bif_body = BifurcationRequest.model_validate(req.payload)
            bif_payload = bif_body.model_dump()
            seed_axis = validate_parameter_sweep_trial(bif_payload, bif_body.sweep_param)
            validate_analysis_trial(
                bif_payload, axis_seed=bif_body.sweep_min if seed_axis else None
            )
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
            seed_axis = validate_parameter_sweep_trial(
                heat_payload, heat_body.param_x, heat_body.param_y
            )
            lower_seed = heat_body.x_min if heat_body.param_x == "seed" else heat_body.y_min
            validate_analysis_trial(heat_payload, axis_seed=lower_seed if seed_axis else None)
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
        raise AnalysisJobValidationError("invalid_analysis_payload") from exc


def run_analysis_job_task(
    analysis: AnalysisKind,
    payload_dump: dict[str, Any],
    _job_context: StudioJobContext,
) -> dict[str, object]:
    """Execute one validated analysis payload and return a public result dict."""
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
    job_context:
        Context supplied by the registered process worker, never serialised.
    payload:
        JSON object with ``analysis``, ``payload`` and ``parameter_order``.
        The explicit parameter-name sequence preserves stable sensitivity
        ordering across transports that sort JSON object keys.

    Returns
    -------
    dict[str, object]
        Existing public analysis result, including its evidence metadata.

    Raises
    ------
    ValueError
        The envelope or selected analysis payload is invalid.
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
    request_id: str | None = None,
) -> dict[str, Any]:
    """Validate and submit one analysis job; return the public job receipt.

    Parameters
    ----------
    job_manager : StudioJobService
        Existing job admission and custody owner.
    req : AnalysisJobRequest
        Scientific analysis request, validated before admission.
    request_id : str or None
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

    try:
        record = job_manager.submit_process_task(
            kind="analysis",
            owner="studio",
            request_id=request_id,
            task_path="sc_neurocore.studio.api.analysis_jobs:execute_analysis_process_task",
            payload={
                "analysis": analysis,
                "payload": payload_dump,
                "parameter_order": list(payload_dump.get("params") or {}),
            },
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
        "status_route": f"/api/studio/jobs/{record.job_id}",
        "duration_ms": duration,
        "dt_ms": dt,
    }
