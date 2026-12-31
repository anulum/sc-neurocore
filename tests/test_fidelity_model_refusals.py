# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — refusals of the energy, working-memory and field models on every lane

"""Every lane answers a refused argument, and a state out of range, with one kind of error."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from sc_neurocore.neurons.models.amari_field import AmariNeuralField
from sc_neurocore.neurons.models.brunel_wang import BrunelWangNeuron
from sc_neurocore.neurons.models.compte_wm import CompteWMNeuron
from tests.fidelity_model_batches import (
    BATCHES,
    LANES,
    dispatcher_batch,
    require_lane,
    wrapper_batch,
)


@pytest.mark.parametrize("lane", LANES)
@pytest.mark.parametrize("model", list(BATCHES))
def test_a_refused_argument_is_a_value_error(model: str, lane: str) -> None:
    """The dispatcher refuses it before it asks for the lane, so that no lane is needed here."""
    batch = BATCHES[model]
    with pytest.raises(ValueError, match=next(iter(batch.refused))):
        dispatcher_batch(model)(**batch.arguments | batch.refused, backend=lane)


@pytest.mark.parametrize("lane", LANES)
@pytest.mark.parametrize("model", list(BATCHES))
@pytest.mark.filterwarnings("ignore:overflow encountered in multiply:RuntimeWarning")
def test_a_state_out_of_its_range_is_a_floating_point_error(model: str, lane: str) -> None:
    """The arguments are valid, and the refusal speaks of what the recurrence computed from them."""
    require_lane(model, lane)
    batch = BATCHES[model]
    with pytest.raises(FloatingPointError):
        dispatcher_batch(model)(**batch.arguments | batch.beyond, backend=lane)


@pytest.mark.parametrize("lane", ["go", "mojo"])
@pytest.mark.parametrize("model", list(BATCHES))
def test_a_compiled_kernel_hands_its_status_on(model: str, lane: str) -> None:
    """A wrapper that is called past the dispatcher names what its kernel returned."""
    require_lane(model, lane)
    batch = BATCHES[model]
    for changed, status in zip((batch.refused, batch.beyond), batch.statuses, strict=True):
        with pytest.raises((FloatingPointError, ValueError)) as refusal:
            wrapper_batch(lane, model, batch.arguments | changed)
        assert str(refusal.value) == status.format(lane=lane.title())


@pytest.mark.parametrize("model", list(BATCHES))
def test_the_julia_kernel_marks_its_refusals(model: str) -> None:
    """A refused argument and a state out of range arrive as two kinds of Python error."""
    require_lane(model, "julia")
    batch = BATCHES[model]
    with pytest.raises(ValueError):
        wrapper_batch("julia", model, batch.arguments | batch.refused)
    with pytest.raises(FloatingPointError):
        wrapper_batch("julia", model, batch.arguments | batch.beyond)


@pytest.mark.parametrize("lane", ["go", "mojo", "julia"])
@pytest.mark.parametrize("model", list(BATCHES))
def test_a_wrapper_computes_what_the_python_model_does(model: str, lane: str) -> None:
    """Every argument reaches its own parameter: none of them has its default value."""
    require_lane(model, lane)
    batch = BATCHES[model]
    computed = wrapper_batch(lane, model, batch.arguments)
    expected = dispatcher_batch(model)(**batch.arguments, backend="python")
    assert set(computed) == set(expected)
    for name, values in expected.items():
        np.testing.assert_allclose(computed[name], values, rtol=0.0, atol=2.0e-10)


#: Input traces that no lane gets to see, and what the dispatcher says to them.
_INPUTS: list[tuple[str, dict[str, Any], str]] = [
    ("energy_lif", {"currents": [[80.0], [0.0]]}, "EnergyLIF current must be finite"),
    ("energy_lif", {"currents": [80.0, np.nan]}, "EnergyLIF current must be finite"),
    ("sc_normalized_energy_lif", {"currents": [[30.0], [0.0]]}, "current must be finite"),
    ("sc_normalized_energy_lif", {"currents": [30.0, np.inf]}, "current must be finite"),
    ("brunel_wang", {"s_nmda_rec": [[0.1] * 6]}, "must be one-dimensional and equal-length"),
    ("brunel_wang", {"s_nmda_rec": [0.1] * 5}, "must be one-dimensional and equal-length"),
    ("brunel_wang", {"s_gaba": [0.1] * 5 + [-0.1]}, "must be finite and non-negative"),
    ("brunel_wang", {"s_gaba": [0.1] * 5 + [np.nan]}, "must be finite and non-negative"),
    ("compte_wm", {"external_events": [[0] * 6]}, "must be one-dimensional and equal-length"),
    ("compte_wm", {"external_events": [0] * 5}, "must be one-dimensional and equal-length"),
    ("compte_wm", {"currents": [1.0] * 5 + [np.inf]}, "Compte current input must be finite"),
    ("amari_field", {"u_init": [0.1]}, "u_init must be a finite vector with at least two sites"),
    ("amari_field", {"u_init": [0.1, np.nan]}, "u_init must be a finite vector"),
    ("amari_field", {"currents": np.zeros((2, 4))}, "must have shape"),
    ("amari_field", {"currents": [np.nan]}, "currents must contain only finite values"),
]


@pytest.mark.parametrize(("model", "changed", "reason"), _INPUTS)
def test_an_input_trace_outside_the_contract_is_refused(
    model: str, changed: dict[str, Any], reason: str
) -> None:
    """The dispatcher checks shapes, lengths and values once for all lanes."""
    with pytest.raises(ValueError, match=reason):
        dispatcher_batch(model)(**BATCHES[model].arguments | changed)


@pytest.mark.parametrize("name", ["recurrent_events", "external_events", "inhibitory_events"])
@pytest.mark.parametrize("value", [0.7, -0.4, 2, np.nan])
def test_an_event_other_than_zero_and_one_is_refused(name: str, value: float) -> None:
    """A fraction is refused instead of running the batch without the event."""
    events = {name: [0, 1, 0, 0, 1, value]}
    with pytest.raises(ValueError, match="events must contain only zero or one"):
        dispatcher_batch("compte_wm")(**BATCHES["compte_wm"].arguments | events)


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int64, np.float32])
def test_an_event_trace_may_have_any_number_type(dtype: type[np.generic]) -> None:
    """Zeros and ones are the same events, whatever type holds them."""
    batch = BATCHES["compte_wm"].arguments
    rows = {name: np.asarray(values, dtype) for name, values in batch.items() if "events" in name}
    assert len(rows) == 3
    expected = dispatcher_batch("compte_wm")(**batch, backend="python")
    computed = dispatcher_batch("compte_wm")(**batch | rows, backend="python")
    for name, values in expected.items():
        np.testing.assert_array_equal(computed[name], values)


@pytest.mark.parametrize("lane", LANES)
@pytest.mark.parametrize("steps", [0, 1])
@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
@pytest.mark.parametrize("model", ["brunel_wang", "compte_wm"])
def test_a_refractory_time_outside_its_range_is_refused(
    model: str, value: float, steps: int, lane: str
) -> None:
    """A batch without steps would hand the value back as the final state."""
    arguments = BATCHES[model].of(steps) | {"ref_remaining": value}
    with pytest.raises(ValueError, match="^ref_remaining must be finite and non-negative$"):
        dispatcher_batch(model)(**arguments, backend=lane)


@pytest.mark.parametrize("model", list(BATCHES))
def test_an_unknown_lane_is_refused(model: str) -> None:
    """A misspelt name is an error of the caller and no absent lane."""
    dispatcher = importlib.import_module(f"sc_neurocore.accel.{model}")
    assert not dispatcher.backend_available("fortran")
    batch = BATCHES[model]
    with pytest.raises(ValueError, match=f"^unknown {batch.title} backend: fortran$"):
        dispatcher_batch(model)(**batch.arguments, backend="fortran")


#: Model objects, a batch that they run and one whose second step leaves the range of the model.
_UNITS: dict[str, tuple[Any, list[Any], list[Any]]] = {
    "brunel_wang": (
        BrunelWangNeuron,
        [[0.1, 0.1], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        [[0.1, 1.0e308], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
    ),
    "compte_wm": (
        CompteWMNeuron,
        [[0.1, 0.1], [1, 0], [0, 1], [1, 1]],
        [[0.1, 1.0e6], [1, 0], [0, 1], [1, 1]],
    ),
    "amari_field": (
        AmariNeuralField,
        [[0.1, 0.1]],
        [[0.1, 1.0e308]],
    ),
}


@pytest.mark.parametrize("lane", LANES)
@pytest.mark.parametrize("model", list(_UNITS))
@pytest.mark.filterwarnings("ignore:overflow encountered in multiply:RuntimeWarning")
def test_a_refused_batch_leaves_the_unit_as_it_was(model: str, lane: str) -> None:
    """The first step of the batch is valid, and its result is not kept either."""
    require_lane(model, lane)
    unit_class, valid, beyond = _UNITS[model]
    unit = unit_class(tau=1.0e-3, dt=1.0e3) if model == "amari_field" else unit_class()
    unit.simulate(*valid, backend=lane)
    before = {name: np.copy(value) for name, value in vars(unit).items()}
    with pytest.raises(FloatingPointError):
        unit.simulate(*beyond, backend=lane)
    for name, value in vars(unit).items():
        np.testing.assert_array_equal(value, before[name])
