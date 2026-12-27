# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the backends of the rate-adaptation and McKean models refuse
"""Every backend refuses the states and inputs that the Python model refuses, with the same type of error."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia
from tests.native_lane_requirement import require_native_lane
from tests.rate_model_batches import BATCHES, REFUSED

_COMPILED = ("go", "mojo")
_WRAPPERS = (*_COMPILED, "julia")
_EVERY_TRACE = [(model, name) for model, batch in BATCHES.items() for name in batch.traces]


def _dispatcher(model: str) -> ModuleType:
    """Return the module that selects a backend for a model."""
    return importlib.import_module(f"sc_neurocore.accel.{model}")


def _need(model: str, lane: str) -> None:
    """Skip a lane that this host does not have; a hosted job that builds it refuses instead."""
    if lane == "rust":
        require_engine()
    elif lane == "julia":
        require_julia()
    elif lane != "python":
        require_native_lane(_dispatcher(model), lane, subject=model)


def _wrapper(lane: str, model: str) -> Callable[..., Any]:
    """Return the batch function of one lane, called with the parameters and the traces by name."""
    where = "julia.neurons" if lane == "julia" else f"{lane}.{model}"
    module = importlib.import_module(f"sc_neurocore.accel.{where}")
    function: Callable[..., Any] = getattr(module, f"simulate_{model}")
    return function


def _traces(model: str, currents: list[float]) -> dict[str, list[float]]:
    """Return the input traces of a model for the given currents; a uniform of one half draws nothing special."""
    if model == "sc_stochastic_rate_adaptation":
        return {"currents": currents, "uniforms": [0.5] * len(currents)}
    return {"currents": currents}


@pytest.mark.parametrize(
    ("case", "lane"), [(case, lane) for case, batch in REFUSED.items() for lane in batch.lanes]
)
def test_a_state_that_the_model_refuses_ends_the_batch_on_every_backend(
    case: str, lane: str
) -> None:
    """No backend goes on with a state that the Python model does not accept."""
    batch = REFUSED[case]
    _need(batch.model, lane)
    simulate = getattr(_dispatcher(batch.model), f"simulate_{batch.model}")
    without_a_step = simulate(**_traces(batch.model, []), **batch.changed, backend=lane)
    assert without_a_step["events"].size == 0
    with pytest.raises(ValueError):
        simulate(**_traces(batch.model, [batch.current]), **batch.changed, backend=lane)


@pytest.mark.parametrize("model", BATCHES)
def test_the_choice_of_a_backend_refuses_what_none_could_run(model: str) -> None:
    """A table, a value that is not finite and an unknown name end before a backend is asked."""
    dispatcher = _dispatcher(model)
    simulate = getattr(dispatcher, f"simulate_{model}")
    traces = BATCHES[model].traces
    for name in traces:
        for faulty in (np.zeros((2, 2)), [0.0, 0.0, 0.0, np.nan]):
            with pytest.raises(ValueError, match=" must be finite "):
                simulate(**{**traces, name: faulty}, backend="python")
    with pytest.raises(ValueError, match=r"^unknown .* backend: cuda$"):
        simulate(**traces, backend="cuda")
    assert not dispatcher.backend_available("cuda")


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize("case", REFUSED)
def test_a_wrapper_names_the_refused_state(case: str, lane: str) -> None:
    """Called without the dispatcher, a wrapper raises the same error and says that it was the state."""
    batch = REFUSED[case]
    _need(batch.model, lane)
    arguments = {**BATCHES[batch.model].parameters, **batch.changed}
    with pytest.raises(ValueError, match=r"rejected (the transition of step 0|RK4 candidate)\b"):
        _wrapper(lane, batch.model)(**arguments, **_traces(batch.model, [batch.current]))


@pytest.mark.parametrize("lane", ("python", "julia", "go", "mojo"))
def test_the_triangular_recurrence_refuses_a_state_beyond_the_numbers(lane: str) -> None:
    """Its Python model has the other contract: a state out of range is a floating-point error."""
    _need("sc_triangular_mckean", lane)
    simulate = _dispatcher("sc_triangular_mckean").simulate_sc_triangular_mckean
    assert simulate([], backend=lane)["events"].size == 0
    with pytest.raises(FloatingPointError):
        simulate([1.0e308], backend=lane)


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize("model", BATCHES)
def test_a_wrapper_refuses_a_faulty_parameter(model: str, lane: str) -> None:
    """The check of the parameters belongs to the kernel, also for a caller of the wrapper itself."""
    _need(model, lane)
    arguments = {**BATCHES[model].parameters, "dt": -0.1}
    with pytest.raises(ValueError, match=r"rejected (the transition of step 0|configuration)\b"):
        _wrapper(lane, model)(**arguments, **BATCHES[model].traces)


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize(("model", "name"), _EVERY_TRACE)
def test_a_wrapper_refuses_a_table_and_a_value_that_is_not_finite(
    model: str, name: str, lane: str
) -> None:
    """The refusal names the trace and needs neither a library nor Julia."""
    batch = BATCHES[model]
    simulate = _wrapper(lane, model)
    with pytest.raises(ValueError, match=rf"^{name} must be one-dimensional: got shape \(2, 2\)$"):
        simulate(**batch.parameters, **{**batch.traces, name: np.zeros((2, 2))})
    with pytest.raises(ValueError, match=f"^{name} must contain only finite values$"):
        simulate(**batch.parameters, **{**batch.traces, name: [0.0, 0.0, 0.0, np.nan]})


@pytest.mark.parametrize("lane", _WRAPPERS)
def test_a_wrapper_needs_one_uniform_for_each_current(lane: str) -> None:
    """A shorter trace of random numbers would be read beyond its end."""
    batch = BATCHES["sc_stochastic_rate_adaptation"]
    simulate = _wrapper(lane, "sc_stochastic_rate_adaptation")
    with pytest.raises(ValueError, match="^currents and uniforms length mismatch: 4 vs 3$"):
        simulate(**batch.parameters, currents=[1.0] * 4, uniforms=[0.5] * 3)


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize("uniform", [-0.1, 1.0])
def test_a_wrapper_refuses_a_uniform_outside_its_interval(lane: str, uniform: float) -> None:
    """A random number is at least zero and below one; one would never be below a probability."""
    _need("sc_stochastic_rate_adaptation", lane)
    batch = BATCHES["sc_stochastic_rate_adaptation"]
    with pytest.raises(ValueError, match=r"rejected (the transition of step 0|current)\b"):
        _wrapper(lane, "sc_stochastic_rate_adaptation")(
            **batch.parameters, currents=[1.0], uniforms=[uniform]
        )


@pytest.mark.parametrize("lane", ("python", "julia", "go", "mojo"))
def test_a_hazard_below_the_resolution_of_one_still_draws(lane: str) -> None:
    """The probability is computed without a subtraction from one, which would round it to zero."""
    _need("sc_stochastic_rate_adaptation", lane)
    simulate = _dispatcher("sc_stochastic_rate_adaptation").simulate_sc_stochastic_rate_adaptation
    result = simulate(currents=[-1000.0], uniforms=[0.0], backend=lane)
    assert result["events"].tolist() == [1]
    assert 0.0 < result["a_final"] < 1.0e-40
