# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio API request schemas

"""Typed request bodies shared by the Studio responsibility routers."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    StringConstraints,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.studio.event_detection import DEFAULT_EVENT_DETECTION, EventDetection
from sc_neurocore.studio.model_numeric_contracts import DEFAULT_FUNCTION_LOWERING, STUDIO_Q_FORMATS
from sc_neurocore.studio.model_run_contract import (
    CATALOGUE_CURRENT_DEFAULTS,
    DEFAULT_CATALOGUE_CURRENT,
)

FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PositiveFiniteFloat = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
StudioProtocol = Literal["constant", "step", "ramp", "pulse", "sine"]
StudioTrial = Literal["replay", "fresh"]
ExperimentSeed = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]
# Preserve integer constructor tokens before the model declares their numeric kind.
ModelParameter = Annotated[int, Field(strict=True)] | FiniteFloat


class SimulateRequest(BaseModel):
    """Request body for direct equation-playground simulation in Studio.

    The body is fail-closed: unknown keys are rejected, the protocol must be
    one of the supported injection protocols (a typo never becomes
    ``constant``), the sine frequency is explicit, and the randomness
    contract is explicit: ``seed`` fixes the diffusion-noise generator and
    keys the counter-based draws of a stochastic run (``xi``, ``rand()``,
    ``randn()`` or ``poisson()`` in the equations), ``trial`` selects replay
    of a trial (cacheable) or a fresh trial whose drawn seed is reported.
    """

    model_config = ConfigDict(extra="forbid")

    equations: list[str]
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, FiniteFloat] | None = None
    init: dict[str, FiniteFloat] | None = None
    dt: PositiveFiniteFloat = 0.1
    duration: PositiveFiniteFloat = 100.0
    current: FiniteFloat = 0.0
    protocol: StudioProtocol = "constant"
    frequency_hz: PositiveFiniteFloat = 10.0
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"


class ModelSimulateRequest(BaseModel):
    """Request body for model-catalogue simulation in Studio.

    The body is fail-closed: unknown keys are rejected, parameter overrides and
    the timestep must be finite numbers (booleans and strings are not numbers),
    and the protocol must be one of the supported injection protocols. Model-
    specific validation (unknown parameter names, integer fields, unsupported
    step inputs) is performed by the run contract and reported as
    :class:`ModelInputErrorDetail`.
    """

    model_config = ConfigDict(extra="forbid")

    # Accept ``model_name`` as well so the field matches the rest of the model API
    # surface (fi-curve, characterize, sensitivity, …) and the Studio frontend,
    # which sends ``model_name`` consistently.
    name: str = Field(validation_alias=AliasChoices("name", "model_name"))
    params: dict[str, ModelParameter] | None = None
    dt: PositiveFiniteFloat | None = None
    duration: PositiveFiniteFloat = 100.0
    current: SerializeAsAny[FiniteFloat] = DEFAULT_CATALOGUE_CURRENT
    protocol: StudioProtocol = "constant"
    frequency_hz: PositiveFiniteFloat = 10.0
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"

    @model_validator(mode="after")
    def _apply_catalogue_current_default(self) -> Self:
        """Use the catalogue launch current when the request omits it."""
        default = CATALOGUE_CURRENT_DEFAULTS.get(self.name)
        if default is not None and "current" not in self.model_fields_set:
            self.current = default
        return self

    @field_validator("current", mode="wrap")
    @classmethod
    def _preserve_current_integer(cls, raw: object, handler: ValidatorFunctionWrapHandler) -> float:
        """Keep an admitted integer token for the model's drive validation."""
        validated: float = handler(raw)
        return raw if isinstance(raw, int) else validated


class ModelInputErrorDetail(BaseModel):
    """422 detail for a model-run request rejected before any simulation step."""

    error: Literal["invalid_model_input"]
    model: str | None
    field: str
    reason: str


class ExperimentRejectedDetail(BaseModel):
    """422 detail for a simulation request the experiment contract refuses."""

    error: Literal["experiment_rejected"]
    field: str
    reason: str
    execution_mode: Literal["refused", "job_required"]
    recommended_route: str | None = None


class NativeToolUnavailableDetail(BaseModel):
    """503 detail for an analysis that needs a native tool the host lacks."""

    error: Literal["native_tool_unavailable"]
    tools: list[str]
    reason: str


class ModelSimulationFailureDetail(BaseModel):
    """422 detail for a validated model run that failed numerically at a step."""

    error: Literal["model_simulation_failed"]
    model: str
    backend: Literal["python", "rust"]
    step: int
    time_ms: float
    diagnostic: str


class RequestValidationErrorItem(BaseModel):
    """One body-validation error as produced by the request schema."""

    loc: list[str | int]
    msg: str
    type: str


class ModelRunErrorResponse(BaseModel):
    """422 response body of every route that executes a catalogue model run."""

    detail: (
        ModelInputErrorDetail
        | ModelSimulationFailureDetail
        | ExperimentRejectedDetail
        | list[RequestValidationErrorItem]
        | str
    )


MODEL_RUN_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: {
        "model": ModelRunErrorResponse,
        "description": (
            "Request rejected before simulation (invalid_model_input or "
            "experiment_rejected, the latter also for an oversized synchronous run "
            "that must be submitted as a job), run failed numerically at a named "
            "step (model_simulation_failed), or body validation failed."
        ),
    }
}


class NativeToolUnavailableResponse(BaseModel):
    """503 response body when the host lacks the C compiler of the bit-true kernel."""

    detail: NativeToolUnavailableDetail


PRECISION_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    **MODEL_RUN_ERROR_RESPONSES,
    503: {
        "model": NativeToolUnavailableResponse,
        "description": (
            "The bit-true fixed-point run needs a native C compiler that is not "
            "installed on this host (native_tool_unavailable); nothing is estimated "
            "in its place."
        ),
    },
}


class FICurveRequest(BaseModel):
    """Constant-current firing-rate sweep sharing one resolved trial across levels."""

    equations: list[str] | None = None
    model_name: str | None = None
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, ModelParameter] | None = None
    init: dict[str, float] | None = None
    dt: float = Field(default=0.1, gt=0)
    duration: float = Field(default=200.0, gt=0)
    i_min: float = 0.0
    i_max: float = 50.0
    i_steps: int = Field(default=25, ge=2, le=100)
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"


class DclsEvaluateRequest(BaseModel):
    """Request body for DCLS kernel parity evaluation.

    The centre, the width and the weights are signed 16-bit Q8.8 words. A vector that is given
    decides the number of taps; ``n_taps`` may be left out then and has to agree if it is stated.
    """

    centre_q88: int = Field(default=512, ge=0, le=32767)
    sigma_q88: int = Field(default=512, gt=0, le=32767)
    n_taps: int = Field(default=8, ge=1, le=256)
    spikes: list[int] | None = Field(default=None, min_length=1, max_length=256)
    weights_q88: list[Annotated[int, Field(ge=-32768, le=32767)]] | None = Field(
        default=None, min_length=1, max_length=256
    )


class BenchmarkRunRequest(BaseModel):
    """Request body for local Studio benchmark runs."""

    n_channels: int = Field(default=512, ge=16, le=8192)
    n_taps: int = Field(default=32, ge=4, le=256)
    repeats: int = Field(default=12, ge=3, le=50)


class BenchmarkContributeRequest(BaseModel):
    """Request body for benchmark-databank contribution uploads."""

    submission: dict[str, Any]
    handle: str = Field(default="", max_length=40)


class CompileRequest(BaseModel):
    """Request body for equation-to-SystemVerilog compilation."""

    model_config = ConfigDict(extra="forbid")

    equations: list[str] = Field(min_length=1)
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, float] | None = None
    init: dict[str, float] | None = None
    module_name: str = "sc_neuron"


class DirectCompileRequest(CompileRequest):
    """Direct RTL export with its historical default module name."""

    module_name: str = "sc_ode_neuron"


class ModelCompileRequest(BaseModel):
    """Request body for schema-backed catalogue-model RTL compilation."""

    model_name: str = Field(min_length=1)
    params: dict[str, float] = Field(default_factory=dict)
    dt: float | None = Field(default=None, gt=0)
    integrator: str | None = Field(default=None, min_length=1)
    function_lowering: Literal["v2", "lut-v1"] = Field(
        default=DEFAULT_FUNCTION_LOWERING,
        description="Use function units (v2) or the smaller lookup tables (lut-v1) in RTL and C.",
    )
    q_format: str = Field(
        default="Q8.8",
        pattern=r"^Q\d+\.\d+$",
        description="Supported model compiler formats: " + ", ".join(STUDIO_Q_FORMATS) + ".",
    )
    module_name: str | None = Field(default=None, min_length=1)

    @field_validator("q_format")
    @classmethod
    def validate_model_q_format(cls, value: str) -> str:
        """Refuse unoffered geometries before admitting a compiler worker.

        Parameters
        ----------
        value : str
            Syntactically valid fixed-point format from the request.

        Returns
        -------
        str
            Original spelling of an offered format, including zero padding.

        Raises
        ------
        ValueError
            The geometry is invalid or the model compiler does not offer it.
        """
        if QFormat.from_string(value).q_label not in STUDIO_Q_FORMATS:
            raise ValueError(
                "Choose a supported model compiler format: " + ", ".join(STUDIO_Q_FORMATS)
            )
        return value


class ModelCosimRequest(ModelCompileRequest):
    """Request body for real selected-model RTL co-simulation."""

    current: float = Field(default=10.0, allow_inf_nan=False)
    n_steps: int = Field(default=128, ge=1, le=2048)


class SynthesisTerminalRequest(BaseModel):
    """Request body for digest-bound selected-model synthesis and PnR."""

    compile_traceability: dict[str, Any]
    cosim_parity: dict[str, Any]
    target: Literal["ice40", "ecp5"] = "ecp5"
    verilog: str = Field(min_length=1, max_length=2 * 1024 * 1024)


def require_axis_span(axis: str, lower: float, upper: float) -> None:
    """Refuse a sweep axis with equal bounds, which would run every point on one value.

    Parameters
    ----------
    axis : str
        Name of the axis in the refusal.
    lower : float
        First value of the axis.
    upper : float
        Last value of the axis.

    Raises
    ------
    ValueError
        The bounds are equal.
    """
    if lower == upper:
        raise ValueError(
            f"{axis} axis bounds must differ: equal minimum and maximum would run every point of "
            f"the {axis} axis on one parameter value"
        )


class BifurcationRequest(BaseModel):
    """Request body for one-parameter numerical extrema sweeps.

    The response is labelled ``numerical-extrema-sweep``: the late-run
    extrema of one state trace per parameter value under the configured
    drive. Points share one stochastic trial unless the catalogue seed
    itself is swept as the parameter.
    """

    equations: list[str] | None = None
    model_name: str | None = None
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, ModelParameter] | None = None
    init: dict[str, float] | None = None
    dt: float = 0.1
    duration: float = 200.0
    current: float = 10.0
    protocol: StudioProtocol = "constant"
    frequency_hz: PositiveFiniteFloat = 10.0
    sweep_param: str
    sweep_min: float
    sweep_max: float
    sweep_steps: int = Field(default=30, ge=5, le=80)
    variable: str | None = None
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"

    @model_validator(mode="after")
    def _refuse_a_sweep_without_span(self) -> Self:
        """Refuse equal bounds, which would run every point on one configuration."""
        require_axis_span("sweep", self.sweep_min, self.sweep_max)
        return self


class SensitivityRequest(BaseModel):
    """Measure rate elasticity with the same drive and trial for all simulations."""

    equations: list[str] | None = None
    model_name: str | None = None
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, ModelParameter] | None = None
    init: dict[str, float] | None = None
    dt: float = 0.1
    duration: float = 200.0
    current: float = 10.0
    protocol: StudioProtocol = "constant"
    frequency_hz: PositiveFiniteFloat = 10.0
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"

    def perturbation_parameters(self) -> dict[str, float | int]:
        """Return the parameters to measure, keeping the model RNG seed fixed."""
        parameters = dict(self.params or {})
        if self.model_name:
            parameters.pop("seed", None)
        return parameters


class NullclineRequest(BaseModel):
    """Request body for two-dimensional nullcline analysis.

    ``current`` is the input the drift field is evaluated at and ``held``
    fixes every equation variable that is not swept (an unlisted one is held
    at its initial value). Invalid grid samples are reported as validity
    masks, never as zero derivatives.
    """

    model_config = ConfigDict(extra="forbid")

    equations: list[str]
    params: dict[str, FiniteFloat]
    var_names: list[str]
    ranges: dict[str, list[FiniteFloat]]
    grid_size: int = Field(default=60, ge=20, le=150)
    current: FiniteFloat = 0.0
    held: dict[str, FiniteFloat] | None = None


class PrecisionRequest(BaseModel):
    """Request body for float64 versus bit-true fixed-point comparisons.

    ``q_format`` names the word (``Q8.8`` = 16 bits, 8 fractional; 8 to 32
    bits), ``overflow`` and ``rounding`` the kernel's accumulate and product
    policies. Values the word cannot hold are rejected, never clamped.
    """

    model_config = ConfigDict(extra="forbid")

    equations: list[str]
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, FiniteFloat] | None = None
    init: dict[str, FiniteFloat] | None = None
    dt: PositiveFiniteFloat = 0.1
    duration: PositiveFiniteFloat = 200.0
    current: FiniteFloat = 10.0
    protocol: StudioProtocol = "constant"
    frequency_hz: PositiveFiniteFloat = 10.0
    q_format: Annotated[str, StringConstraints(pattern=r"^Q\d{1,2}\.\d{1,2}$")] = "Q8.8"
    overflow: Literal["saturate", "wrap"] = "saturate"
    rounding: Literal["truncate", "nearest"] = "truncate"


class AdaptivePrecisionAutoTuneRequest(BaseModel):
    """Request body for adaptive synapse-precision auto-tuning."""

    model_config = ConfigDict(extra="forbid")
    objective: Literal["minimal_luts_under_error_target"] = Field(
        default="minimal_luts_under_error_target",
        description="Minimise sum(width × log2(length)) subject to each synapse's error budget.",
    )
    layer_weights: list[list[list[float]] | list[float]]
    layer_names: list[str] | None = None
    target_error_percent: float = Field(default=6.0, gt=0.0, le=10.0)
    min_bits: int = Field(default=4, ge=1, le=32)
    max_bits: int = Field(default=16, ge=1, le=32)
    min_length: int = Field(default=32, ge=1, le=65536)
    max_length: int = Field(default=4096, ge=1, le=262144)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)


class AdaptivePrecisionFormalBundleRequest(AdaptivePrecisionAutoTuneRequest):
    """Request a formal bundle for the same feasible plan as the auto-tuner."""

    module_name: str = Field(
        default="adaptive_precision_plan",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$",
        json_schema_extra={"not": {"pattern": r"[\r\n]"}},
    )


class PresetActionResolveRequest(BaseModel):
    """Request body for resolving one preset action template."""

    overrides: dict[str, Any] = Field(default_factory=dict)


class PresetActionsExecuteAllRequest(BaseModel):
    """Request body for executing all actions attached to a preset."""

    action_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PresetDefaultFlowRunRequest(BaseModel):
    """Request body for running a preset's default action flow."""

    action_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PresetDefaultFlowVerifyRequest(BaseModel):
    """Request body for verifying a preset default-flow plan."""

    action_order: list[str]
    template_fingerprints: dict[str, Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]]
    plan_fingerprint_sha256: Annotated[str | None, StringConstraints(pattern=r"^[0-9a-f]{64}$")] = (
        None
    )


class PresetDefaultFlowGuardedRunRequest(BaseModel):
    """Request body for running a preset flow with fingerprint guards."""

    action_order: list[str]
    template_fingerprints: dict[str, Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]]
    plan_fingerprint_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    action_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PresetDefaultFlowRunFromContractRequest(BaseModel):
    """Request body for running a preset flow from a stored contract."""

    contract: dict[str, Any]
    action_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PresetDefaultFlowAttestRequest(BaseModel):
    """Request body for attesting a completed preset flow run."""

    run_result: dict[str, Any]


class StudioIdentityServiceAccountUpdateRequest(BaseModel):
    """Request body for admin service-account metadata updates."""

    roles: list[str] = Field(min_length=1)
    active: bool
    expires_at_utc: str | None = None


class StudioBrowserUserUpdateRequest(BaseModel):
    """Request body for admin browser-user metadata updates."""

    roles: list[str] = Field(min_length=1)
    active: bool
    expires_at_utc: str | None = None


class StudioBrowserUserCreateRequest(BaseModel):
    """Request body for admin browser-user creation."""

    username: str = Field(min_length=1, max_length=128)
    principal_id: str = Field(min_length=1, max_length=256)
    roles: list[str] = Field(min_length=1)
    password: str = Field(min_length=12, max_length=4096)
    active: bool = True
    expires_at_utc: str | None = None


class StudioBrowserUserPasswordRotateRequest(BaseModel):
    """Request body for admin browser-user password rotation."""

    password: str = Field(min_length=12, max_length=4096)


class StudioBrowserLoginRequest(BaseModel):
    """Request body for browser-user login."""

    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=4096)


class StudioEvidenceBundleRequest(BaseModel):
    """Request body for admin evidence bundle export."""

    project_name: str | None = Field(default=None, min_length=1, max_length=128)
    project_revision: int | None = Field(default=None, strict=True, ge=1)
    project_id: str | None = Field(default=None, max_length=128)
    simulation_results: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    analysis_results: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    model_scan_results: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    weight_restore_results: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    weight_restore_attach_results: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    default_flow_runs: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    default_flow_attestations: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    job_ids: list[str] = Field(default_factory=list, max_length=64)
    include_audit: bool = True
    audit_limit: int = Field(default=100, ge=1, le=1000)
    command_replay: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _named_revision(self) -> Self:
        """Require a named workspace to identify a saved revision or a project."""
        if self.project_revision is not None and self.project_name is None:
            raise ValueError("project_revision requires project_name")
        if self.project_id is not None and self.project_name is None:
            raise ValueError("project_id requires project_name")
        return self


class StudioAuditQuarantineArchiveRequest(BaseModel):
    """Request body for admin audit quarantine archive creation."""

    limit: int = Field(default=100, ge=1, le=1000)


class StudioAuditQuarantineArchiveValidateRequest(BaseModel):
    """Request body for admin audit quarantine archive validation."""

    archive: dict[str, Any]
    manifest: dict[str, Any] | None = None


class StudioAuditQuarantineArchiveRestoreRequest(BaseModel):
    """Request body for admin audit quarantine archive restore materialization."""

    archive: dict[str, Any]
    manifest: dict[str, Any] | None = None


class StudioAuditQuarantineArchivePurgeRequest(BaseModel):
    """Request body for admin audit quarantine archive retention purges.

    ``reviewed_job_ids`` holds the prune candidates of the plan that was reviewed. It is
    required, and no other archive is removed, because a purge cannot be undone.
    """

    retain_latest: int = Field(default=10, ge=1, le=1000)
    reviewed_job_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        min_length=1, max_length=1000
    )


class StudioTrainingWeightRestoreRequest(BaseModel):
    """Request body for admin training weight-restore materialization."""

    source_job_id: str = Field(min_length=1, max_length=128)
    expected_config_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )


class StudioTrainingWeightAttachRequest(BaseModel):
    """Request body for admin training weight-restore attach.

    ``mode`` names which of two different runs is being started.
    ``warm_start`` begins a new run from the restored weights with a fresh
    optimiser and generator at epoch zero. ``exact_resume`` continues the
    source run from its recorded position, restoring the optimiser and
    generator states and the epoch already reached; it is refused when the
    saved position belongs to a different configuration or architecture, and
    when ``epochs`` does not exceed those that the source run finished,
    because ``epochs`` is the total of both runs.
    """

    source_job_id: str = Field(min_length=1, max_length=128)
    config: dict[str, Any] = Field(default_factory=dict)
    expected_config_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    mode: Literal["warm_start", "exact_resume"] = "warm_start"


class StudioTrainingWeightLiveAttachRequest(BaseModel):
    """Request body for admin training weight-restore live attach."""

    target_job_id: str = Field(min_length=1, max_length=128)
    source_job_id: str = Field(min_length=1, max_length=128)
    expected_config_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )


class PresetDefaultFlowAttestationVerifyRequest(BaseModel):
    """Request body for verifying a preset flow attestation."""

    run_result: dict[str, Any]
    attestation: dict[str, Any]


class CompareRequest(BaseModel):
    """Request body for comparing two Studio simulation configurations."""

    config_a: dict[str, Any]
    config_b: dict[str, Any]


class FreqResponseRequest(BaseModel):
    """Request body for frequency-response analysis.

    The drive is ``bias · (1 + depth · sin(2π f t))``. ``amplitude`` named the
    mean-zero sine this analysis used before; a request that still sends it
    is refused as obsolete. Phase is relative to the signed drive's maximum.
    The effective simulation step must give strictly more than two samples
    per drive period for a sweep point to be measured. Measured points restart
    from one resolved stochastic trial seed.
    """

    equations: list[str] | None = None
    model_name: str | None = None
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, ModelParameter] | None = None
    init: dict[str, float] | None = None
    dt: float = Field(default=0.1, gt=0.0, allow_inf_nan=False)
    duration: float = Field(default=200.0, gt=0.0, allow_inf_nan=False)
    bias: float = 10.0
    depth: float = Field(default=0.5, gt=0.0, lt=1.0)
    amplitude: float | None = None
    freq_min: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    freq_max: float = Field(default=100.0, gt=0.0, allow_inf_nan=False)
    n_freqs: int = Field(default=15, ge=3, le=50)
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"

    @model_validator(mode="after")
    def _ordered_sweep_bounds(self) -> Self:
        """Keep a fixed frequency or an ascending range."""
        if self.freq_max < self.freq_min:
            raise ValueError("freq_max must be at least freq_min")
        return self

    @field_validator("amplitude")
    @classmethod
    def _amplitude_is_retired(cls, value: float | None) -> float | None:
        if value is not None:
            raise ValueError(
                "amplitude was the mean-zero sine's amplitude; the frequency response now "
                "drives bias · (1 + depth · sin 2πft): send bias and depth"
            )
        return value

    @field_validator("bias")
    @classmethod
    def _bias_is_an_operating_point(cls, value: float) -> float:
        if not math.isfinite(value) or value == 0.0:
            raise ValueError("bias must be a finite, non-zero current")
        return value


class HeatmapRequest(BaseModel):
    """Request body for two-parameter response heatmap analysis.

    Every grid point uses the requested drive and one resolved trial seed.
    A catalogue sweep over the seed itself uses the selected seed at each point.
    Explicitly set `dt` to null to use the catalogue model's default, an override
    in `params`, or a timestep selected by a grid axis.
    """

    equations: list[str] | None = None
    model_name: str | None = None
    threshold: str | None = None
    detection: EventDetection = DEFAULT_EVENT_DETECTION
    reset: str | None = None
    params: dict[str, ModelParameter] | None = None
    init: dict[str, float] | None = None
    dt: float | None = 0.1
    duration: float = 100.0
    current: float = 10.0
    protocol: StudioProtocol = "constant"
    frequency_hz: PositiveFiniteFloat = 10.0
    param_x: str
    x_min: float
    x_max: float
    x_steps: int = Field(default=15, ge=3, le=30)
    param_y: str
    y_min: float
    y_max: float
    y_steps: int = Field(default=15, ge=3, le=30)
    seed: ExperimentSeed | None = None
    trial: StudioTrial = "replay"

    @model_validator(mode="after")
    def _refuse_an_axis_without_span(self) -> Self:
        """Refuse an axis with equal bounds, which would repeat one row or column."""
        require_axis_span("x", self.x_min, self.x_max)
        require_axis_span("y", self.y_min, self.y_max)
        return self


class AnalysisJobRequest(BaseModel):
    """Request body for asynchronous heavy analysis job submission.

    The ``analysis`` field selects the synchronous analysis kind. ``payload``
    must match the corresponding synchronous request schema (for example
    :class:`BifurcationRequest` when ``analysis`` is ``bifurcation``;
    :class:`ModelSimulateRequest` or :class:`SimulateRequest` when
    ``analysis`` is ``simulate``, the route for a run the synchronous
    simulation routes refuse as oversized).
    """

    analysis: Literal[
        "fi_curve", "frequency_response", "bifurcation", "heatmap", "sensitivity", "simulate"
    ]
    payload: dict[str, Any] = Field(default_factory=dict)


class NetworkRequest(BaseModel):
    """Request body for balanced excitatory-inhibitory network simulation.

    Weights are membrane jumps in millivolts in the post-pre convention
    (``w_ei`` is inhibitory-to-excitatory). ``ext_rate`` is the rate in hertz
    of each of the 800 external excitatory inputs every neuron receives; about
    9.4 Hz reaches threshold. See :mod:`sc_neurocore.studio.network`.
    """

    n_exc: int = Field(default=80, ge=10, le=500)
    n_inh: int = Field(default=20, ge=5, le=200)
    w_ee: float = 0.1
    w_ei: float = 0.4
    w_ie: float = 0.1
    w_ii: float = 0.4
    p_conn: float = Field(default=0.2, ge=0.01, le=1.0)
    ext_rate: float = Field(default=12.0, ge=0.0, le=1000.0)
    duration: float = Field(default=200.0, gt=0, le=2000)
    dt: float = Field(default=0.1, gt=0)


class ModelExperimentExportRequest(ModelSimulateRequest):
    """Export request for one catalogue-model experiment.

    Identical to :class:`ModelSimulateRequest` plus the ``mode`` discriminator,
    so an export resolves through the same fail-closed contract that runs it:
    the timestep, protocol, randomness and parameter overrides an export claims
    are the ones the run would use.
    """

    mode: Literal["model"]


class OdeExperimentExportRequest(SimulateRequest):
    """Export request for one equation-playground experiment.

    Identical to :class:`SimulateRequest` plus the ``mode`` discriminator.
    """

    mode: Literal["ode"]


#: Body of ``/api/codegen`` and ``/api/export/replay-pack``. ``mode`` is
#: required: a request that does not say which kind of experiment it describes
#: is rejected rather than assumed to be a model.
ExperimentExportRequest = Annotated[
    ModelExperimentExportRequest | OdeExperimentExportRequest,
    Field(discriminator="mode"),
]
