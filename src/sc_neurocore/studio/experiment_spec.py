# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio effective experiment contract

"""One effective experiment specification for every Studio simulation run.

A request (catalogue model or equation playground) is resolved into an
:class:`ExperimentSpec` before anything runs: the model revision (package
version, module and descriptor digests, canonical schema profile) or the
equation digest, the numerical profile and the effective time step, the exact
step count (an oversized synchronous run is refused, never shortened), the
typed initial state, every protocol parameter with the drive digest, the
randomness contract (kind, seed, seed source, replay or fresh trial), the
backend selection with its rejected alternatives and the runtime digest. The
spec's digest is the cache key, so two runs that differ in any of these cannot
share a cached result, and a fresh stochastic trial is never cached. Explicit
request defaults resolve to the same spec as omitted ones.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import platform
import re
import secrets
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sc_neurocore._version import VERSION
from sc_neurocore.neurons import equation_builder
from sc_neurocore.neurons.equation_names import name_as_read, names_as_read
from sc_neurocore.neurons.equation_random import draws_in
from sc_neurocore.neurons.equation_refusals import EquationRefusal
from sc_neurocore.neurons.equation_text import read_equations, read_reset
from sc_neurocore.neurons.facet_receipts import descriptor_contract_digest_of
from sc_neurocore.neurons.model_catalogue import descriptor_path
from sc_neurocore.neurons.model_identity import SCHEMA_DIR as _SCHEMA_DIR
from sc_neurocore.neurons.model_identity import ModelIdentityError, schema_for_class
from sc_neurocore.neurons.model_profile import resolve_profile
from sc_neurocore.neurons.seed_domain import (
    UNIVERSAL_SEED_DOMAIN,
    SeedDomain,
    SeedOutOfDomain,
    check_seed,
    seed_domain,
)
from sc_neurocore.neurons.universal_dsl import load_schema
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.event_detection import (
    EventDetection,
    EventDetectionRefusal,
    read_event_detection,
    stated_detection,
)
from sc_neurocore.studio.model_run_contract import (
    CATALOGUE_CURRENT_DEFAULTS,
    DEFAULT_CATALOGUE_CURRENT,
    STUDIO_DEFAULT_DT_MS,
    SUPPORTED_PROTOCOLS,
    DriveTrace,
    ModelInputError,
    ModelRunInputs,
    resolve_drive_trace,
    native_timestep_unit,
    resolve_model_run_inputs,
)
from sc_neurocore.studio.platform.analysis_limits import simulation_step_count
from sc_neurocore.studio.simulation import (
    MAX_STEPS,
    _make_current_trace,
    _requested_steps,
    _step_limit,
    _validate_observation,
)
from sc_neurocore.studio.state_layout import declared_state

#: Version 1 also held the step limit of the route that resolved the request.
EXPERIMENT_SCHEMA_VERSION = "studio.experiment-spec.v2"
JOB_MAX_STEPS = 2_000_000
SIMULATION_JOB_ROUTE = "POST /api/analysis/jobs"
DEFAULT_NOISE_SEED = 0
FRESH_SEED_BITS = 16

MODEL_REQUEST_FIELDS = (
    "name",
    "params",
    "dt",
    "duration",
    "current",
    "protocol",
    "frequency_hz",
    "seed",
    "trial",
)
ODE_REQUEST_FIELDS = (
    "equations",
    "threshold",
    "detection",
    "reset",
    "params",
    "init",
    "dt",
    "duration",
    "current",
    "protocol",
    "frequency_hz",
    "seed",
    "trial",
)

Source = Literal["model", "ode"]
Trial = Literal["replay", "fresh"]
RandomnessKind = Literal[
    "none", "seeded-model", "diffusion-noise", "counter-draws", "counter-draws+diffusion-noise"
]
SeedSource = Literal["none", "request", "model-default", "playground-default", "drawn"]
ExecutionMode = Literal["refused", "job_required"]

_NOISE_PATTERN = re.compile(r"\bxi\b")
_PROTOCOL_FRACTIONS: dict[str, dict[str, float]] = {
    "step": {"step_onset_fraction": 0.2, "step_offset_fraction": 0.8},
    "ramp": {"ramp_start": 0.0},
    "pulse": {"pulse_period_steps": 0.2, "pulse_on_fraction_of_period": 0.2},
}


class ExperimentRejected(AuthoredRefusal):
    """Raised when a request cannot become one effective experiment.

    Parameters
    ----------
    field : str
        Request field that failed.
    reason : str
        Deliberately authored reason; never generated exception text.
    execution_mode : ExecutionMode, default="refused"
        ``job_required`` when the run is valid but too large for the
        synchronous route and must be submitted as a job.
    """

    def __init__(
        self, *, field: str, reason: str, execution_mode: ExecutionMode = "refused"
    ) -> None:
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason
        self.execution_mode: ExecutionMode = execution_mode

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "experiment_rejected",
            "field": self.field,
            "reason": self.reason,
            "execution_mode": self.execution_mode,
            "recommended_route": SIMULATION_JOB_ROUTE
            if self.execution_mode == "job_required"
            else None,
        }


def _sha256_json(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, allow_nan=False, default=str, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime_block() -> dict[str, str]:
    return {
        "package_version": VERSION,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "equation_builder_sha256": _sha256_file(Path(equation_builder.__file__)),
    }


def _draw_seed(domain: SeedDomain) -> int:
    """Draw a fresh seed from the domain the model declares.

    A model that declares nothing is given the narrowest domain any seeded
    model has, which is what this function used for every model before the
    domains were declared.
    """
    low, high = domain
    return low + secrets.randbelow(high - low + 1)


@dataclass(frozen=True, slots=True, init=False)
class ExperimentSpec:
    """The resolved, digest-bound specification of one Studio run.

    ``public`` is the path-free specification (with ``experiment_sha256``);
    ``run_kwargs`` is the executable material for the run entrypoint and is
    never returned to a client; ``cacheable`` is ``False`` for a fresh
    stochastic trial.
    """

    source: Source
    _public_json: str
    _run_kwargs_json: str
    cacheable: bool
    n_steps: int
    dt: float
    duration_ms: float

    def __init__(
        self,
        source: Source,
        public: dict[str, Any],
        run_kwargs: dict[str, Any],
        cacheable: bool,
        n_steps: int,
        dt: float,
        duration_ms: float,
    ) -> None:
        # The JSON text keeps no mutable alias to the caller or to an export.
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "_public_json", json.dumps(public, allow_nan=False))
        object.__setattr__(self, "_run_kwargs_json", json.dumps(run_kwargs, allow_nan=False))
        object.__setattr__(self, "cacheable", cacheable)
        object.__setattr__(self, "n_steps", n_steps)
        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "duration_ms", duration_ms)

    @property
    def public(self) -> dict[str, Any]:
        """Return an independent JSON projection of the sealed specification."""
        result: dict[str, Any] = json.loads(self._public_json)
        return result

    @property
    def run_kwargs(self) -> dict[str, Any]:
        """Return independent execution inputs; mutations cannot alter this run."""
        result: dict[str, Any] = json.loads(self._run_kwargs_json)
        return result

    @property
    def experiment_sha256(self) -> str:
        """Digest of the public specification: the cache key of the run."""
        return str(self.public["experiment_sha256"])

    def to_public_dict(self) -> dict[str, Any]:
        """Return the path-free experiment specification."""
        return self.public


def _finish(
    *,
    source: Source,
    body: dict[str, Any],
    run_kwargs: dict[str, Any],
    cacheable: bool,
    n_steps: int,
    dt: float,
    duration_ms: float,
) -> ExperimentSpec:
    body = {"schema_version": EXPERIMENT_SCHEMA_VERSION, "source": source, **body}
    body["experiment_sha256"] = _sha256_json(body)
    body["cache"] = {"key": body["experiment_sha256"], "cacheable": cacheable}
    return ExperimentSpec(
        source=source,
        public=body,
        run_kwargs=run_kwargs,
        cacheable=cacheable,
        n_steps=n_steps,
        dt=dt,
        duration_ms=duration_ms,
    )


def _require_known_fields(request: Mapping[str, Any], fields: tuple[str, ...]) -> None:
    """Refuse a field that no run reads, because its value would have no effect."""
    unknown = sorted(name for name in request if name not in fields)
    if unknown:
        raise ExperimentRejected(
            field=unknown[0],
            reason=(
                f"an experiment of this kind does not use {', '.join(unknown)}; "
                f"its fields are {', '.join(fields)}"
            ),
        )


def _experiment_limit(value: object) -> int:
    """Distinguish a malformed caller limit from a valid job-sized run."""
    try:
        return _step_limit(value)
    except ValueError as exc:
        raise ExperimentRejected(field="max_steps", reason="must be a positive integer") from exc


def _steps(
    duration: float, dt: float, *, max_steps: int, legacy_clock: bool, has_job: bool = True
) -> int:
    ratio = duration / dt
    if not math.isfinite(ratio):
        raise ExperimentRejected(
            field="duration",
            reason=(
                "duration and dt require more steps than Studio supports; "
                "reduce duration or increase dt"
            ),
        )
    requested = _requested_steps(duration, dt, legacy_clock=legacy_clock)
    if requested < 1:
        raise ExperimentRejected(
            field="duration",
            reason=f"duration {duration} ms with dt {dt} ms yields no complete step",
        )
    if requested > max_steps and not has_job:
        raise ExperimentRejected(
            field="duration",
            reason=(
                f"{requested} steps exceed the limit of {max_steps} for this request, which no "
                "job runs; the run is not shortened, reduce duration or increase dt"
            ),
        )
    if requested > max(max_steps, JOB_MAX_STEPS):
        raise ExperimentRejected(
            field="duration",
            reason=(
                f"{requested} steps exceed the limit of {JOB_MAX_STEPS} for one run of a job; "
                "the run is not shortened, reduce duration or increase dt"
            ),
        )
    if requested > max_steps:
        raise ExperimentRejected(
            field="duration",
            reason=(
                f"{requested} steps exceed the synchronous limit of {max_steps}; the run is not "
                "shortened, submit it as a job, reduce duration or increase dt"
            ),
            execution_mode="job_required",
        )
    try:
        _validate_observation(requested, dt)
    except ModelInputError as refusal:
        raise ExperimentRejected(field=refusal.field, reason=refusal.reason) from refusal
    return requested


def _protocol_block(
    *, protocol: str, current: float, frequency_hz: float, samples: np.ndarray[Any, Any]
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "kind": protocol,
        "current": current,
        "frequency_hz": frequency_hz if protocol == "sine" else None,
        "drive_sha256": hashlib.sha256(
            np.ascontiguousarray(samples, dtype=np.float64).tobytes()
        ).hexdigest(),
        "drive_unit": "model-defined",
    }
    block.update(_PROTOCOL_FRACTIONS.get(protocol, {}))
    return block


def _model_revision(inputs: ModelRunInputs) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the model revision block and the numerical profile block."""
    cls = inputs.cls
    module_file = inspect.getsourcefile(cls)
    revision: dict[str, Any] = {
        "class_name": inputs.model,
        "module": cls.__module__,
        "module_sha256": _sha256_file(Path(module_file)) if module_file else "",
        "descriptor_sha256": "",
        "descriptor_contract_digest": "",
        "schema_profile": "",
        "schema_sha256": "",
    }
    path = descriptor_path(inputs.model)
    descriptor = inputs.descriptor
    if descriptor is not None and path.is_file():
        revision["descriptor_sha256"] = _sha256_file(path)
        revision["descriptor_contract_digest"] = descriptor_contract_digest_of(path)
    numerical: dict[str, Any] = {
        "method": descriptor.integration_method if descriptor is not None else "",
        "family": "",
        "dt": inputs.dt,
        "dt_source": inputs.dt_source,
        "step_ms": inputs.step_ms,
        "substeps": 1,
        "time_unit": "ms",
    }
    try:
        stem = schema_for_class(inputs.model)
        schema_path = _SCHEMA_DIR / f"{stem}.toml"
        if not schema_path.exists():
            schema_path = schema_path.with_suffix(".json")
        schema = load_schema(schema_path)
    except (ModelIdentityError, FileNotFoundError, ValueError):
        return revision, numerical
    revision["schema_profile"] = stem
    # Match load_schema's precedence. Do not seal an empty digest if a
    # successfully loaded profile disappears before it can be fingerprinted.
    candidate = _SCHEMA_DIR / f"{stem}.toml"
    if not candidate.is_file():
        candidate = _SCHEMA_DIR / f"{stem}.json"
    revision["schema_sha256"] = _sha256_file(candidate)
    profile = resolve_profile(schema, stem=stem)
    numerical["family"] = profile.numerical.family
    numerical["substeps"] = profile.numerical.substeps
    numerical["time_unit"] = profile.numerical.time_unit or "ms"
    numerical["method"] = numerical["method"] or profile.numerical.method
    return revision, numerical


def _model_seed_plan(
    inputs: ModelRunInputs, *, seed: int | None, trial: Trial
) -> tuple[SeedDomain | None, int | None, SeedSource]:
    """Validate the model's seed contract and identify what execution must use."""
    # The public Wong-Wang step draws two Gaussian samples from the global
    # generator. A pack cannot reconstruct that stream from the request.
    if inputs.model == "WongWangUnit" and inputs.effective_parameters()["sigma"] != 0.0:
        raise ExperimentRejected(
            field="params.sigma",
            reason="WongWangUnit uses unrecorded Gaussian noise; set sigma to 0 for a reproducible experiment",
        )
    contract = inputs.contracts.overridable.get("seed")
    if contract is None:
        if seed is not None:
            raise ExperimentRejected(
                field="seed",
                reason=f"{inputs.model} declares no randomness contract; a seed is not accepted",
            )
        return None, None, "none"
    override = "seed" in inputs.overrides_applied
    if override and seed is not None:
        raise ExperimentRejected(
            field="seed", reason="seed given both as a parameter override and as the seed field"
        )
    domain = seed_domain(inputs.cls)
    if trial == "fresh":
        return domain, None, "drawn"
    if override:
        seed = int(inputs.constructor_kwargs["seed"])
    if seed is not None:
        try:
            check_seed(inputs.model, seed, domain)
        except SeedOutOfDomain as refusal:
            # Keep the domain in the authored refusal instead of entering the constructor.
            raise ExperimentRejected(field="seed", reason=str(refusal)) from refusal
        return domain, seed, "request"
    default = contract.require_default(
        ExperimentRejected(
            field="seed",
            reason=(
                f"{inputs.model} draws independent entropy when no seed is given; pass a "
                "seed for a replay or request trial=fresh"
            ),
        )
    )
    return domain, int(default), "model-default"


def _model_randomness(
    inputs: ModelRunInputs, *, seed: int | None, trial: Trial
) -> tuple[dict[str, Any], int | None]:
    """Materialize the randomness of one model run from its validated plan."""
    domain, recorded_seed, source = _model_seed_plan(inputs, seed=seed, trial=trial)
    if domain is None:
        return {
            "kind": "none",
            "seed": None,
            "seed_source": "none",
            "trial": trial,
            "effective_trial": "replay",
            "generator": None,
            "note": "deterministic model: a fresh trial equals a replay",
        }, None
    if source == "drawn":
        recorded_seed = _draw_seed(domain)
    return {
        "kind": "seeded-model",
        "seed": recorded_seed,
        "seed_source": source,
        "trial": trial,
        "effective_trial": trial,
        "generator": "model seed field",
    }, recorded_seed if source == "drawn" or seed is not None else None


def _model_execution(
    request: Mapping[str, Any], max_steps: int, *, legacy_clock: bool = False, has_job: bool = True
) -> tuple[ModelRunInputs, dict[str, Any], dict[str, Any], int]:
    """Resolve constructor inputs and the randomness shared by model runs and analysis."""
    _require_known_fields(request, MODEL_REQUEST_FIELDS)
    name = request["name"]
    params = request.get("params")
    inputs = resolve_model_run_inputs(name, params, request.get("dt"))
    seed = request.get("seed")
    trial: Trial = request.get("trial", "replay")
    protocol = request.get("protocol", "constant")
    current = request.get(
        "current", CATALOGUE_CURRENT_DEFAULTS.get(name, DEFAULT_CATALOGUE_CURRENT)
    )
    if not isinstance(current, Integral) or isinstance(current, bool):
        current = float(current)
    frequency_hz = float(request.get("frequency_hz", 10.0))
    duration = float(request.get("duration", 100.0))
    inputs = resolve_model_run_inputs(name, params, request.get("dt"), legacy_clock=legacy_clock)
    randomness, effective_seed = _model_randomness(inputs, seed=seed, trial=trial)
    run_params = {} if params is None else dict(params)
    if effective_seed is not None:
        run_params["seed"] = effective_seed
        inputs = resolve_model_run_inputs(
            name, run_params, request.get("dt"), legacy_clock=legacy_clock
        )
    run_kwargs = {
        "name": name,
        "param_overrides": run_params or None,
        "dt": request.get("dt"),
        "duration": duration,
        "current": current,
        "protocol": protocol,
        "frequency_hz": frequency_hz,
        "use_fast_path": False,
        "max_steps": max_steps,
        "legacy_clock": legacy_clock,
    }
    n_steps = _steps(
        duration,
        inputs.step_ms,
        max_steps=max_steps,
        legacy_clock=legacy_clock,
        has_job=has_job,
    )
    return inputs, randomness, run_kwargs, n_steps


def _model_drive(inputs: ModelRunInputs, run_kwargs: dict[str, Any], n_steps: int) -> DriveTrace:
    """Resolve the sampled drive with the validated step limit."""
    return resolve_drive_trace(
        inputs,
        protocol=run_kwargs["protocol"],
        current=run_kwargs["current"],
        duration=run_kwargs["duration"],
        frequency_hz=run_kwargs["frequency_hz"],
        max_steps=n_steps,
        legacy_clock=run_kwargs["legacy_clock"],
    )


def run_model_analysis_sample(request: Mapping[str, Any]) -> dict[str, Any]:
    """Execute a sweep point with the ordinary model and its validated randomness."""
    from sc_neurocore.studio.model_simulate import simulate_resolved_model

    inputs, _, run_kwargs, n_steps = _model_execution(request, MAX_STEPS)
    trace = _model_drive(inputs, run_kwargs, n_steps)
    return simulate_resolved_model(inputs, trace)


def resolve_model_experiment(
    request: Mapping[str, Any],
    *,
    max_steps: int = MAX_STEPS,
    legacy_clock: bool = False,
    has_job: bool = True,
) -> ExperimentSpec:
    """Resolve a catalogue-model request into its effective experiment.

    Parameters
    ----------
    request : Mapping[str, Any]
        The fields of :data:`MODEL_REQUEST_FIELDS`; only ``name`` is required.
    max_steps : int, default=MAX_STEPS
        Positive integer step limit for this caller. A larger run is rejected
        with ``execution_mode = job_required`` when a job can answer the request.
    legacy_clock : bool, default=False
        Restore the sampling convention of a sealed v1 or v2 replay only.
    has_job : bool, default=True
        Whether a job can answer the request, so that a run above ``max_steps`` is
        referred to it.

    Returns
    -------
    ExperimentSpec
        Validated numerical settings and execution inputs.

    Raises
    ------
    ModelInputError
        From the run contract (unknown model, parameter, unsupported step).
    ExperimentRejected
        A field that no model run uses, a seed on a deterministic model, a seed
        given twice, no complete step or an oversized run. Also raised when the
        selected model's descriptor cannot be parsed or read for the
        experiment's provenance.
    """
    max_steps = _experiment_limit(max_steps)
    inputs, randomness, run_kwargs, n_steps = _model_execution(
        request, max_steps, legacy_clock=legacy_clock, has_job=has_job
    )
    name = run_kwargs["name"]
    duration = run_kwargs["duration"]
    protocol = run_kwargs["protocol"]
    frequency_hz = run_kwargs["frequency_hz"]
    trace = _model_drive(inputs, run_kwargs, n_steps)
    revision, numerical = _model_revision(inputs)
    if not legacy_clock and native_timestep_unit(name) == "s":
        numerical["time_unit"] = "s"
    _source, _stem, declared = declared_state(name)
    body: dict[str, Any] = {
        "model": revision,
        "numerical": numerical,
        "steps": {
            "n_steps": n_steps,
            "duration_requested_ms": duration,
            "duration_effective_ms": n_steps * inputs.step_ms,
        },
        "parameters": inputs.effective_parameters(),
        "initial_state": {spec.name: spec.declared_init for spec in declared},
        "initial_state_source": "descriptor-declared; the run reports the constructed snapshot",
        "protocol": _protocol_block(
            protocol=protocol,
            current=trace.current,
            frequency_hz=frequency_hz,
            samples=trace.samples,
        ),
        "randomness": randomness,
        "backend": {
            "selected": "python",
            "rejected": [
                {
                    "name": "rust-batch",
                    "reason": "transports the soma voltage only, under a declared name or not at all; no initial snapshot, default construction; not admitted for custody runs",
                }
            ],
        },
        "runtime": {
            **_runtime_block(),
            "model_simulator_sha256": _sha256_file(Path(__file__).with_name("model_simulate.py")),
        },
    }
    return _finish(
        source="model",
        body=body,
        run_kwargs=run_kwargs,
        cacheable=randomness["effective_trial"] == "replay",
        n_steps=n_steps,
        dt=inputs.step_ms,
        duration_ms=duration,
    )


@contextmanager
def _reading(field: str) -> Iterator[None]:
    """Name the request field whose text or names the equation reader refuses."""
    try:
        yield
    except EquationRefusal as refusal:
        raise ExperimentRejected(field=field, reason=str(refusal)) from refusal


def _event_rule(request: Mapping[str, Any]) -> EventDetection:
    """Return the event rule of an equation request."""
    with _reading("reset"):
        try:
            return read_event_detection(request.get("detection"), request.get("reset"))
        except EventDetectionRefusal as refusal:
            raise ExperimentRejected(field="detection", reason=str(refusal)) from refusal


def _equation_variables(equations: list[str]) -> list[str]:
    """Return the variables of the equations under the names that they read."""
    with _reading("equations"):
        return [name_as_read(name) for name in read_equations(equations)]


def _named_values(request: Mapping[str, Any], field: str, kind: str) -> dict[str, float]:
    """Return the values of one request field under the names that the equations read."""
    with _reading(field):
        return names_as_read(dict(request.get(field) or {}), kind)


def _ode_randomness_kind(
    equations: list[str], threshold: str | None, reset: str | None, seed: int | None
) -> RandomnessKind:
    """Classify draws and reject a seed that cannot affect the equations."""
    expressions = list(equations) + [text for text in (threshold, reset) if text]
    noise = any(_NOISE_PATTERN.search(text) is not None for text in expressions)
    # rand(), randn() and poisson() are counter-based draws keyed by the same seed;
    # they are read from each equation's right-hand side, the threshold and every
    # reset assignment's right-hand side, as ``from_equations`` reads them.
    with _reading("equations"):
        sides = read_equations(equations)
    with _reading("reset"):
        rules = read_reset(reset)
    draws = draws_in([*sides.values(), threshold, *rules.values()])
    if seed is not None and not (noise or draws):
        raise ExperimentRejected(
            field="seed",
            reason=(
                "the equations reference no diffusion noise (xi) and no random draw "
                "(rand, randn, poisson); a seed is not accepted"
            ),
        )
    if draws:
        return "counter-draws+diffusion-noise" if noise else "counter-draws"
    return "diffusion-noise" if noise else "none"


def _validate_ode_trial(request: Mapping[str, Any]) -> None:
    """Check equation headers and seed use without initializing a solver."""
    equations = list(request.get("equations") or [])
    if not equations:
        raise ExperimentRejected(field="equations", reason="at least one equation is required")
    _equation_variables(equations)
    _event_rule(request)
    _ode_randomness_kind(
        equations, request.get("threshold"), request.get("reset"), request.get("seed")
    )


def validate_analysis_trial(request: Mapping[str, Any], *, axis_seed: float | None = None) -> None:
    """Check the sweep's trial and timing without sampling its varying parameters.

    A catalogue seed axis supplies each endpoint in turn as a constructor seed.
    Other grid coordinates and parameter domains belong to the sampled analysis.
    The model's effective step defines the clock for admission.
    """
    model = request.get("model_name")
    supplied_dt = request.get("dt")
    if model:
        params = request.get("params") or {}
        seed_params = {"seed": params["seed"]} if "seed" in params else {}
        if axis_seed is not None:
            seed_params["seed"] = axis_seed
        inputs = resolve_model_run_inputs(model, seed_params, supplied_dt)
        _model_seed_plan(inputs, seed=request.get("seed"), trial=request.get("trial", "replay"))
        dt = inputs.step_ms
    else:
        _validate_ode_trial(request)
        dt = STUDIO_DEFAULT_DT_MS if supplied_dt is None else float(supplied_dt)
    simulation_step_count(float(request.get("duration", 100.0)), dt)


def replay_without_a_draw(request: Mapping[str, Any]) -> dict[str, Any]:
    """Return the replay that shows what the inputs of a request alone decide.

    A fresh trial draws its seed when it runs and uses no other, so a check before the run
    depends neither on a draw nor on a seed in the request. Its replay takes the default seed
    of the model, or the least seed that the model accepts if it has no default.

    Parameters
    ----------
    request : Mapping[str, Any]
        A validated simulation or analysis. A replay comes back as it is, also one that
        lacks the seed that its model needs.

    Returns
    -------
    dict[str, Any]
        The request with the trial ``replay`` and the seed for the check.
    """
    replay = {**request, "trial": "replay"}
    if request.get("trial") != "fresh":
        return replay
    replay["seed"] = None
    model = request.get("name") or request.get("model_name")
    if not model:
        return replay
    inputs = resolve_model_run_inputs(model, None, request.get("dt"))
    contract = inputs.contracts.overridable.get("seed")
    if contract is None:
        return replay
    params = request.get("params") or {}
    replay["params"] = {name: value for name, value in params.items() if name != "seed"}
    if contract.default is None:
        replay["seed"] = seed_domain(inputs.cls)[0]
    return replay


def validate_simulation_admission(
    request: Mapping[str, Any], *, max_steps: int
) -> tuple[float, float]:
    """Check a schema-validated simulation and return its duration and effective step.

    Floating-point drives are built during execution. Integer-drive models
    still validate their sampled drive before admission because its integrality
    depends on the step count and protocol.
    """
    duration = float(request["duration"])
    if "equations" in request:
        dt = float(request["dt"])
        _validate_ode_trial(request)
        _steps(duration, dt, max_steps=max_steps, legacy_clock=False)
        return duration, dt
    inputs = resolve_model_run_inputs(request["name"], request.get("params"), request.get("dt"))
    _model_seed_plan(inputs, seed=request.get("seed"), trial=request.get("trial", "replay"))
    n_steps = _steps(duration, inputs.step_ms, max_steps=max_steps, legacy_clock=False)
    if inputs.drive.kind == "int":
        resolve_drive_trace(
            inputs,
            protocol=request["protocol"],
            current=request["current"],
            duration=duration,
            frequency_hz=request["frequency_hz"],
            max_steps=n_steps,
        )
    return duration, inputs.step_ms


def resolve_ode_experiment(
    request: Mapping[str, Any],
    *,
    max_steps: int = MAX_STEPS,
    legacy_clock: bool = False,
    has_job: bool = True,
) -> ExperimentSpec:
    """Resolve an equation-playground request into its effective experiment.

    Initial values without differential equations declare held state. Omitted
    equation variables start at zero; every declared word enters the effective
    specification, cache identity and simulation observation layout.

    Parameters
    ----------
    request : Mapping[str, Any]
        The fields of :data:`ODE_REQUEST_FIELDS`; only ``equations`` is required.
    max_steps : int, default=MAX_STEPS
        Positive integer limit on the number of complete time steps.
    legacy_clock : bool, default=False
        Restore the sampling convention of a sealed v1 or v2 replay only.
    has_job : bool, default=True
        Whether a job can answer the request, so that a run above ``max_steps`` is
        referred to it.

    Returns
    -------
    ExperimentSpec
        Validated numerical settings and execution inputs.

    Raises
    ------
    ExperimentRejected
        A field that no equation run uses, an unparsable equation, two names that an
        equation reads as one, crossings asked for beside a reset, a seed on
        noise-free equations, no complete step or an oversized run.
    """
    max_steps = _experiment_limit(max_steps)
    _require_known_fields(request, ODE_REQUEST_FIELDS)
    equations = list(request.get("equations") or [])
    threshold = request.get("threshold") or None
    reset = request.get("reset") or None
    detection = _event_rule(request)
    params = _named_values(request, "params", "parameter")
    init = _named_values(request, "init", "state")
    dt = float(request.get("dt", STUDIO_DEFAULT_DT_MS))
    duration = float(request.get("duration", 100.0))
    current = float(request.get("current", 0.0))
    protocol = request.get("protocol", "constant")
    frequency_hz = float(request.get("frequency_hz", 10.0))
    seed = request.get("seed")
    trial: Trial = request.get("trial", "replay")
    if protocol not in SUPPORTED_PROTOCOLS:
        raise ExperimentRejected(field="protocol", reason=f"unsupported protocol {protocol!r}")
    if not equations:
        raise ExperimentRejected(field="equations", reason="at least one equation is required")
    variables = _equation_variables(equations)
    equation_variables = set(variables)
    variables.extend(name for name in init if name not in equation_variables)
    initial_state = {name: float(init.get(name, 0.0)) for name in variables}
    kind = _ode_randomness_kind(equations, threshold, reset, seed)
    if kind != "none":
        if trial == "fresh":
            # The equation playground has no catalogue model and so no declared
            # domain; the universal one is what every draw used before models
            # declared theirs.
            effective_seed: int | None = _draw_seed(UNIVERSAL_SEED_DOMAIN)
            seed_source: SeedSource = "drawn"
        elif seed is not None:
            effective_seed = int(seed)
            seed_source = "request"
        else:
            effective_seed = DEFAULT_NOISE_SEED
            seed_source = "playground-default"
        # xi is the counter-based normal draw of its reserved call site since
        # 2026-10-19, keyed by the same seed as rand(), randn() and poisson().
        generators = ["Philox4x32-10 counter draws keyed by the seed"]
        randomness: dict[str, Any] = {
            "kind": kind,
            "seed": effective_seed,
            "seed_source": seed_source,
            "trial": trial,
            "effective_trial": "fresh" if trial == "fresh" else "replay",
            "generator": "; ".join(generators),
        }
    else:
        effective_seed = None
        randomness = {
            "kind": "none",
            "seed": None,
            "seed_source": "none",
            "trial": trial,
            "effective_trial": "replay",
            "generator": None,
            "note": "deterministic equations: a fresh trial equals a replay",
        }
    n_steps = _steps(duration, dt, max_steps=max_steps, legacy_clock=legacy_clock, has_job=has_job)
    try:
        samples = _make_current_trace(protocol, current, n_steps, dt=dt, frequency_hz=frequency_hz)
    except ModelInputError as refusal:
        raise ExperimentRejected(field=refusal.field, reason=refusal.reason) from refusal
    body: dict[str, Any] = {
        "equations": {
            "equations": equations,
            "threshold": threshold,
            "reset": reset,
            **stated_detection(detection),
            "variables": variables,
            "equation_sha256": _sha256_json(
                {
                    "equations": equations,
                    "threshold": threshold,
                    "reset": reset,
                    **stated_detection(detection),
                }
            ),
        },
        "numerical": {
            "method": "euler",
            "family": "ode",
            "dt": dt,
            "dt_source": "request" if "dt" in request else "studio_default",
            "substeps": 1,
            "time_unit": "ms",
        },
        "steps": {
            "n_steps": n_steps,
            "duration_requested_ms": duration,
            "duration_effective_ms": n_steps * dt,
        },
        "parameters": params,
        "initial_state": initial_state,
        "initial_state_source": "request init; omitted equation variables start at 0.0; "
        "additional initial values declare held state",
        "protocol": _protocol_block(
            protocol=protocol, current=current, frequency_hz=frequency_hz, samples=samples
        ),
        "randomness": randomness,
        "backend": {"selected": "python", "rejected": []},
        "runtime": _runtime_block(),
    }
    run_kwargs = {
        "equations": equations,
        "threshold": threshold,
        "reset": reset,
        "params": params or None,
        "init": initial_state,
        "dt": dt,
        "duration": duration,
        "current": current,
        "protocol": protocol,
        "frequency_hz": frequency_hz,
        "seed": effective_seed,
        "max_steps": max_steps,
        "legacy_clock": legacy_clock,
        "detection": detection,
    }
    return _finish(
        source="ode",
        body=body,
        run_kwargs=run_kwargs,
        cacheable=randomness["effective_trial"] == "replay",
        n_steps=n_steps,
        dt=dt,
        duration_ms=duration,
    )


def resolve_experiment(
    request: Mapping[str, Any],
    *,
    max_steps: int = MAX_STEPS,
    legacy_clock: bool = False,
    has_job: bool = True,
) -> ExperimentSpec:
    """Resolve a model or equation request into its effective experiment.

    Parameters
    ----------
    request : Mapping[str, Any]
        The fields of :data:`ODE_REQUEST_FIELDS` when it has ``equations``, else those of
        :data:`MODEL_REQUEST_FIELDS`.
    max_steps : int, default=MAX_STEPS
        Positive integer limit on the number of complete time steps.
    legacy_clock : bool, default=False
        Restore the sampling convention of a sealed v1 or v2 replay only.
    has_job : bool, default=True
        Whether a job can answer the request, so that a run above ``max_steps`` is
        referred to it.

    Returns
    -------
    ExperimentSpec
        Validated numerical settings and execution inputs.

    Raises
    ------
    ExperimentRejected
        The request has a field that its run would not use, or cannot become one
        effective experiment.
    ModelInputError
        The run contract refuses the model, a parameter or the time step.
    """
    if "equations" in request:
        return resolve_ode_experiment(
            request, max_steps=max_steps, legacy_clock=legacy_clock, has_job=has_job
        )
    return resolve_model_experiment(
        request, max_steps=max_steps, legacy_clock=legacy_clock, has_job=has_job
    )


def first_step_arguments(spec: ExperimentSpec) -> dict[str, Any]:
    """Return the arguments of a run that computes only the first step of an experiment.

    The step gets the first sample of the run's own drive. The duration stays, so that a
    sweep of the time step refuses a step that no longer fits into it.

    Parameters
    ----------
    spec : ExperimentSpec
        The resolved experiment.

    Returns
    -------
    dict[str, Any]
        The run arguments of the experiment, stopped after one step of that drive.
    """
    run = spec.run_kwargs
    drive = _make_current_trace(
        run["protocol"], run["current"], spec.n_steps, dt=spec.dt, frequency_hz=run["frequency_hz"]
    )
    return {**run, "protocol": "constant", "current": float(drive[0]), "max_steps": 1}


def require_first_step(spec: ExperimentSpec) -> None:
    """Compute the first step of a run, and pass on what it refuses.

    An equation that cannot be read, or that names a value nobody gave, fails in the first
    step of every run, and a catalogue model checks its parameters together only when it is
    constructed for one.

    Parameters
    ----------
    spec : ExperimentSpec
        The resolved experiment.

    Raises
    ------
    EquationRefusal
        An equation, the threshold or the reset cannot be read.
    ModelInputError
        The constructor of the model refuses the parameters.
    ModelSimulationFailure
        The first step cannot be computed.
    """
    from sc_neurocore.studio.model_simulate import simulate_model
    from sc_neurocore.studio.simulation import simulate

    if spec.source == "model":
        simulate_model(**first_step_arguments(spec))
    else:
        simulate(**first_step_arguments(spec))


def run_experiment(spec: ExperimentSpec) -> dict[str, Any]:
    """Execute a resolved experiment and attach its specification to the result.

    Parameters
    ----------
    spec : ExperimentSpec
        The experiment to run.

    Returns
    -------
    dict[str, Any]
        The result of the run, with the public specification under ``experiment``.

    Raises
    ------
    ModelInputError, ModelSimulationFailure, ValueError
        From the run entrypoints.
    """
    from sc_neurocore.studio.model_simulate import simulate_model
    from sc_neurocore.studio.simulation import simulate

    if spec.source == "model":
        result = simulate_model(**spec.run_kwargs)
    else:
        result = simulate(**spec.run_kwargs)
    result["experiment"] = spec.to_public_dict()
    return result


__all__ = [
    "DEFAULT_NOISE_SEED",
    "EXPERIMENT_SCHEMA_VERSION",
    "JOB_MAX_STEPS",
    "MODEL_REQUEST_FIELDS",
    "ODE_REQUEST_FIELDS",
    "SIMULATION_JOB_ROUTE",
    "ExperimentRejected",
    "ExperimentSpec",
    "first_step_arguments",
    "replay_without_a_draw",
    "require_first_step",
    "resolve_experiment",
    "resolve_model_experiment",
    "resolve_ode_experiment",
    "run_experiment",
    "run_model_analysis_sample",
    "validate_analysis_trial",
    "validate_simulation_admission",
]
