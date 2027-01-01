# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio synchronous analysis execution budget

"""Fail-closed budgets for synchronous SC-NeuroCore Studio analysis requests.

Studio analysis endpoints (single simulations, parameter sweeps, heatmaps,
sensitivity, characterisation) run synchronously inside the FastAPI request
worker. The number of integration steps a request drives is
``simulation_count * ceil(duration / dt)``; both ``duration / dt`` and the
sweep/parameter counts are caller-supplied, so an unbounded request can starve
the worker. This module projects the integration cost of a request and rejects
it before any work runs when it exceeds a configured ceiling, keeping
synchronous analysis bounded and the request worker responsive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal, TypeAlias

DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION = 5_000_000
DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS = 200_000_000
DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS = 4_096

STUDIO_ANALYSIS_REFERENCE_TIMESTEP_MS = 0.1
"""Reference timestep (ms) used to project cost when a request defers ``dt`` to the model default.

Model-based requests may omit ``dt`` and let the named model choose its own
default (``0.1`` ms for the built-in models). Cost projection still needs a
concrete timestep, so this reference is substituted for a deferred ``dt`` only;
an explicit non-positive ``dt`` is left untouched so it fails the timestep gate.
"""

AnalysisBudgetLimit: TypeAlias = Literal[
    "timestep",
    "steps_per_simulation",
    "total_steps",
    "simulations",
]


class AnalysisBudgetError(ValueError):
    """Raised when a synchronous analysis request exceeds its execution budget.

    Parameters
    ----------
    limit : AnalysisBudgetLimit
        Which budget dimension was violated.
    projected : int
        Projected value for the violated dimension (integration steps or
        simulation count) computed from the request.
    allowed : int
        Maximum value permitted for the violated dimension.
    message : str
        Operator-facing summary that must not include local paths or secrets.
    """

    def __init__(
        self,
        *,
        limit: AnalysisBudgetLimit,
        projected: int,
        allowed: int,
        message: str,
    ) -> None:
        super().__init__(message)
        self.limit = limit
        self.projected = projected
        self.allowed = allowed

    def to_public_detail(self) -> dict[str, int | str]:
        """Return a JSON-serializable, path-free HTTP error detail payload."""
        return {
            "allowed": self.allowed,
            "limit": self.limit,
            "projected": self.projected,
            "reason": str(self),
        }


@dataclass(frozen=True, slots=True)
class AnalysisBudget:
    """Ceilings that bound synchronous Studio analysis execution.

    Attributes
    ----------
    max_steps_per_simulation : int, default=DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION
        Maximum integration steps (``ceil(duration / dt)``) for any single
        simulation in a request.
    max_total_steps : int, default=DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS
        Maximum summed integration steps across every simulation a request
        drives (``simulation_count * steps_per_simulation`` for a sweep).
    max_simulations : int, default=DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS
        Maximum number of simulations a single request may drive, independent
        of per-simulation cost.
    """

    max_steps_per_simulation: int = DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION
    max_total_steps: int = DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS
    max_simulations: int = DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS

    def __post_init__(self) -> None:
        """Validate that every budget ceiling is a positive integer."""
        if self.max_steps_per_simulation <= 0:
            raise ValueError("Studio analysis steps-per-simulation budget must be positive.")
        if self.max_total_steps <= 0:
            raise ValueError("Studio analysis total-steps budget must be positive.")
        if self.max_simulations <= 0:
            raise ValueError("Studio analysis simulation-count budget must be positive.")

    def to_public_dict(self) -> dict[str, int]:
        """Return a JSON-serializable, path-free budget payload."""
        return {
            "max_simulations": self.max_simulations,
            "max_steps_per_simulation": self.max_steps_per_simulation,
            "max_total_steps": self.max_total_steps,
        }


@dataclass(frozen=True, slots=True)
class AnalysisCost:
    """Projected synchronous integration cost of an analysis request.

    Attributes
    ----------
    simulation_count : int
        Number of simulations the request drives.
    steps_per_simulation : int
        Largest single-simulation integration-step count among the request's
        simulations.
    total_steps : int
        Summed integration steps across every simulation in the request.
    """

    simulation_count: int
    steps_per_simulation: int
    total_steps: int

    def to_public_dict(self) -> dict[str, int]:
        """Return a JSON-serializable, path-free cost payload."""
        return {
            "simulation_count": self.simulation_count,
            "steps_per_simulation": self.steps_per_simulation,
            "total_steps": self.total_steps,
        }


def simulation_step_count(duration: float, dt: float) -> int:
    """Return the integration-step count for one simulation.

    Parameters
    ----------
    duration : float
        Simulated time span in milliseconds. Must be finite and positive.
    dt : float
        Integration timestep in milliseconds. Must be finite and positive.

    Returns
    -------
    int
        ``ceil(duration / dt)`` integration steps, at least one for a positive interval.

    Raises
    ------
    AnalysisBudgetError
        If the duration or timestep is non-finite or non-positive, or if
        their quotient exceeds the finite numeric range. The error uses
        the ``"timestep"`` limit so callers can surface a path-free 422.
    """
    if not isfinite(duration) or not isfinite(dt) or duration <= 0.0 or dt <= 0.0:
        raise AnalysisBudgetError(
            limit="timestep",
            projected=0,
            allowed=0,
            message="Analysis duration and timestep must be finite and positive.",
        )
    ratio = float(duration) / float(dt)
    if not isfinite(ratio):
        raise AnalysisBudgetError(
            limit="timestep",
            projected=0,
            allowed=0,
            message=(
                "Analysis duration and timestep require more steps than Studio supports. "
                "Shorten the duration or increase the timestep."
            ),
        )
    return max(1, ceil(ratio))


def resolve_request_timestep(dt: float | None) -> float:
    """Return the timestep used to project a request's cost.

    Parameters
    ----------
    dt : float | None
        Caller-supplied timestep in milliseconds, or ``None`` when the request
        defers to the named model's default timestep.

    Returns
    -------
    float
        ``dt`` when supplied, otherwise
        :data:`STUDIO_ANALYSIS_REFERENCE_TIMESTEP_MS`. A supplied non-positive
        ``dt`` is returned unchanged so the timestep gate rejects it.
    """
    if dt is None:
        return STUDIO_ANALYSIS_REFERENCE_TIMESTEP_MS
    return dt


@dataclass(frozen=True, slots=True)
class ModelCostFactors:
    """What one model actually costs per millisecond of simulated time.

    ``ceil(duration / dt)`` is not the work a model does. A model with a
    substepped integrator advances several times per step, and one carrying
    many state variables does several times the arithmetic per advance. A
    budget that ignores both projects the same cost for a one-variable map and
    a ten-variable conductance model and admits requests it should refuse.

    Attributes
    ----------
    dt : float
        Simulated time of one ``step()`` call, resolved from the model rather
        than assumed: the timestep, or the macro step of a model that runs
        ``substeps`` sub-steps per call. Taking the sub-step here counted a
        Hodgkin-Huxley run's calls a hundred times over.
    substeps : int
        Integrator advances per step, from the model's numerical profile.
    state_count : int
        Declared state variables carried per advance, at least one.
    """

    dt: float
    substeps: int
    state_count: int

    @property
    def work_per_step(self) -> int:
        """Return the arithmetic weight of one step relative to a scalar Euler step."""
        return max(1, self.substeps) * max(1, self.state_count)

    def to_public_dict(self) -> dict[str, float | int]:
        """Return a JSON-serializable, path-free cost-factor payload."""
        return {
            "dt": self.dt,
            "state_count": self.state_count,
            "substeps": self.substeps,
            "work_per_step": self.work_per_step,
        }


def resolve_model_cost_factors(
    name: str, dt: float | None, *, params: Mapping[str, object] | None = None
) -> ModelCostFactors:
    """Resolve one model's effective timestep, substeps and state count.

    Falls back to the reference timestep and scalar weights when the model
    cannot be resolved: a budget that raises on an unknown name would turn a
    model-input error into a budget error and report the wrong thing.

    Parameters
    ----------
    name : str
        Catalogue model name.
    dt : float | None
        Requested timestep, or ``None`` to take the model's own default.

    params : Mapping[str, object] | None, default=None
        Constructor overrides, including a model's integration clock alias.

    Returns
    -------
    ModelCostFactors
        The factors the projection should use.
    """
    from sc_neurocore.neurons.model_identity import ModelIdentityError, schema_for_class
    from sc_neurocore.neurons.model_profile import resolve_profile
    from sc_neurocore.neurons.universal_dsl import load_schema
    from sc_neurocore.studio.model_run_contract import (
        ModelInputError,
        declared_macro_step,
        resolve_model_run_inputs,
    )
    from sc_neurocore.studio.state_layout import declared_state

    effective_dt = resolve_request_timestep(dt)
    substeps = 1
    state_count = 1
    try:
        inputs = resolve_model_run_inputs(name, params, dt)
        effective_dt = inputs.step_ms
    except (ModelInputError, KeyError, ValueError):
        # A model whose inputs cannot be resolved may still declare a macro
        # step. Charge its sub-steps: the default clock would undercount them.
        try:
            macro_step = declared_macro_step(name)
        except (ModelInputError, KeyError, ValueError):
            macro_step = None
        if macro_step is None or (dt is not None and dt != macro_step[0]):
            return ModelCostFactors(dt=effective_dt, substeps=substeps, state_count=state_count)
        effective_dt = macro_step[1]
    try:
        stem = schema_for_class(name)
        profile = resolve_profile(load_schema(stem), stem=stem)
        substeps = max(1, int(profile.numerical.substeps))
    except (ModelIdentityError, FileNotFoundError, ValueError, KeyError):
        substeps = 1
    try:
        _source, _stem, declared = declared_state(name)
        state_count = max(1, len(declared))
    except (ModelIdentityError, FileNotFoundError, ValueError, KeyError):
        state_count = 1
    return ModelCostFactors(dt=effective_dt, substeps=substeps, state_count=state_count)


def evaluate_analysis_cost(
    *,
    simulation_count: int,
    duration: float,
    dt: float,
    work_per_step: int = 1,
) -> AnalysisCost:
    """Project the cost of a request whose simulations share one duration/dt.

    Parameters
    ----------
    simulation_count : int
        Number of simulations the request drives. Must be positive.
    duration : float
        Shared simulated time span in milliseconds.
    dt : float
        Shared integration timestep in milliseconds.
    work_per_step : int, default=1
        Arithmetic weight of one step, from
        :meth:`ModelCostFactors.work_per_step`. The default of ``1`` projects a
        scalar single-substep model, which is what a request with no resolvable
        model gets.

    Returns
    -------
    AnalysisCost
        Projected per-simulation and total integration-step counts, weighted by
        ``work_per_step``.

    Raises
    ------
    AnalysisBudgetError
        If ``simulation_count`` is non-positive (``"simulations"`` limit) or the
        timestep is invalid (``"timestep"`` limit).
    """
    if simulation_count <= 0:
        raise AnalysisBudgetError(
            limit="simulations",
            projected=simulation_count,
            allowed=1,
            message="Analysis simulation count must be positive.",
        )
    steps = simulation_step_count(duration, dt) * max(1, work_per_step)
    return AnalysisCost(
        simulation_count=simulation_count,
        steps_per_simulation=steps,
        total_steps=steps * simulation_count,
    )


def evaluate_multi_config_cost(
    configs: Sequence[tuple[float, float] | tuple[float, float, int]],
    *,
    step_cap: int | None = None,
) -> AnalysisCost:
    """Project the cost of a request whose simulations have distinct duration/dt.

    Parameters
    ----------
    configs : Sequence[tuple[float, float] | tuple[float, float, int]]
        One ``(duration, dt)`` pair for a scalar simulation or
        ``(duration, dt, work_per_step)`` for a weighted catalogue simulation.
    step_cap : int | None, default=None
        Optional maximum number of samples the runner can actually execute
        per simulation. Applied before weighting each sample.

    Returns
    -------
    AnalysisCost
        ``steps_per_simulation`` is the largest single-simulation cost and
        ``total_steps`` is the summed cost across ``configs``.

    Raises
    ------
    AnalysisBudgetError
        If ``configs`` is empty (``"simulations"`` limit) or any pair has an
        invalid timestep (``"timestep"`` limit).
    ValueError
        If a supplied step cap is not positive.
    """
    if not configs:
        raise AnalysisBudgetError(
            limit="simulations",
            projected=0,
            allowed=1,
            message="Analysis simulation count must be positive.",
        )
    if step_cap is not None and step_cap < 1:
        raise ValueError("A simulation step cap must be positive.")
    per_simulation = []
    for config in configs:
        steps = simulation_step_count(config[0], config[1])
        if step_cap is not None:
            steps = min(steps, step_cap)
        weight = max(1, config[2]) if len(config) == 3 else 1
        per_simulation.append(steps * weight)
    return AnalysisCost(
        simulation_count=len(configs),
        steps_per_simulation=max(per_simulation),
        total_steps=sum(per_simulation),
    )


def evaluate_nullcline_grid_cost(*, grid_size: int, equation_count: int) -> AnalysisCost:
    """Project the synchronous point-evaluation cost of a nullcline grid.

    Parameters
    ----------
    grid_size : int
        Number of points per axis in the square nullcline grid.
    equation_count : int
        Number of ODE right-hand-side expressions evaluated at each grid point.

    Returns
    -------
    AnalysisCost
        Cost projection where each grid point is treated as one synchronous
        unit of work and ``steps_per_simulation`` records the equation
        evaluations performed at that point.

    Raises
    ------
    AnalysisBudgetError
        If either count is non-positive. The ``"simulations"`` limit is used
        because the grid point count is checked against the same synchronous
        request fan-out ceiling as parameter sweeps.
    """
    if grid_size <= 0 or equation_count <= 0:
        raise AnalysisBudgetError(
            limit="simulations",
            projected=0,
            allowed=1,
            message="Nullcline grid size and equation count must be positive.",
        )
    grid_points = grid_size * grid_size
    return AnalysisCost(
        simulation_count=grid_points,
        steps_per_simulation=equation_count,
        total_steps=grid_points * equation_count,
    )


def evaluate_model_scan_cost(*, model_count: int, duration: float, dt: float) -> AnalysisCost:
    """Project the work of a scan whose models share one scalar timestep.

    Parameters
    ----------
    model_count : int
        Number of catalogue models the scan will simulate.
    duration : float
        Shared simulated time span in milliseconds.
    dt : float
        Shared timestep in milliseconds. Use :func:`evaluate_multi_config_cost`
        when scans use different model clocks or work weights.

    Returns
    -------
    AnalysisCost
        Cost projection where each catalogue model contributes one synchronous
        simulation.

    Raises
    ------
    AnalysisBudgetError
        If ``model_count`` is non-positive (``"simulations"`` limit) or the
        timestep is invalid (``"timestep"`` limit).
    """
    if model_count <= 0:
        raise AnalysisBudgetError(
            limit="simulations",
            projected=model_count,
            allowed=1,
            message="Model-scan catalogue count must be positive.",
        )
    return evaluate_analysis_cost(
        simulation_count=model_count,
        duration=duration,
        dt=dt,
    )


def enforce_analysis_budget(cost: AnalysisCost, budget: AnalysisBudget) -> None:
    """Reject a projected analysis cost that exceeds the configured budget.

    Parameters
    ----------
    cost : AnalysisCost
        Projected request cost from :func:`evaluate_analysis_cost` or
        :func:`evaluate_multi_config_cost`.
    budget : AnalysisBudget
        Active synchronous analysis ceilings.

    Raises
    ------
    AnalysisBudgetError
        If the simulation count, per-simulation steps, or total steps exceed the
        budget. The first violated dimension is reported, in
        simulations -> per-simulation -> total order.
    """
    if cost.simulation_count > budget.max_simulations:
        raise AnalysisBudgetError(
            limit="simulations",
            projected=cost.simulation_count,
            allowed=budget.max_simulations,
            message=(
                "Analysis request drives too many simulations for synchronous execution; "
                "reduce the sweep, grid, or parameter count."
            ),
        )
    if cost.steps_per_simulation > budget.max_steps_per_simulation:
        raise AnalysisBudgetError(
            limit="steps_per_simulation",
            projected=cost.steps_per_simulation,
            allowed=budget.max_steps_per_simulation,
            message=(
                "A single simulation exceeds the synchronous step budget; "
                "shorten the duration or increase the timestep."
            ),
        )
    if cost.total_steps > budget.max_total_steps:
        raise AnalysisBudgetError(
            limit="total_steps",
            projected=cost.total_steps,
            allowed=budget.max_total_steps,
            message=(
                "Analysis request exceeds the synchronous integration-step budget; "
                "reduce the sweep size, duration, or timestep resolution."
            ),
        )


__all__ = [
    "DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS",
    "DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION",
    "DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS",
    "STUDIO_ANALYSIS_REFERENCE_TIMESTEP_MS",
    "AnalysisBudget",
    "AnalysisBudgetError",
    "AnalysisBudgetLimit",
    "AnalysisCost",
    "ModelCostFactors",
    "enforce_analysis_budget",
    "evaluate_analysis_cost",
    "evaluate_multi_config_cost",
    "evaluate_model_scan_cost",
    "evaluate_nullcline_grid_cost",
    "resolve_model_cost_factors",
    "resolve_request_timestep",
    "simulation_step_count",
]
