# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rust RK4 neuron integrator parity tests

"""The Rust engine's RK4 neuron integrator against the Python reference."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pytest

from sc_neurocore.neurons.models.adex import AdExNeuron
from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron
from sc_neurocore.neurons.sc_izhikevich import SCIzhikevichNeuron
from tests.engine_requirement import require_engine


require_engine()
import sc_neurocore_engine as _engine


class _ReferenceFn(Protocol):
    def __call__(self, currents: np.ndarray, *, dt: float) -> dict[str, np.ndarray]: ...


def _python_izhikevich(currents: np.ndarray, *, dt: float) -> dict[str, np.ndarray]:
    neuron = SCIzhikevichNeuron(dt=dt, noise_std=0.0, integrator="rk4")
    v: list[float] = []
    u: list[float] = []
    spikes: list[int] = []
    for idx, current in enumerate(currents):
        if neuron.step(float(current)):
            spikes.append(idx)
        state = neuron.get_state()
        v.append(state["v"])
        u.append(state["u"])
    return {
        "v": np.asarray(v, dtype=np.float64),
        "u": np.asarray(u, dtype=np.float64),
        "spikes": np.asarray(spikes, dtype=np.uint64),
    }


def _python_hodgkin_huxley(currents: np.ndarray, *, dt: float) -> dict[str, np.ndarray]:
    neuron = HodgkinHuxleyNeuron(dt=dt, integrator="rk4")
    v: list[float] = []
    m: list[float] = []
    h: list[float] = []
    n: list[float] = []
    spikes: list[int] = []
    for idx, current in enumerate(currents):
        if neuron.step(float(current)):
            spikes.append(idx)
        v.append(neuron.v)
        m.append(neuron.m)
        h.append(neuron.h)
        n.append(neuron.n)
    return {
        "v": np.asarray(v, dtype=np.float64),
        "m": np.asarray(m, dtype=np.float64),
        "h": np.asarray(h, dtype=np.float64),
        "n": np.asarray(n, dtype=np.float64),
        "spikes": np.asarray(spikes, dtype=np.uint64),
    }


def _python_adex(currents: np.ndarray, *, dt: float) -> dict[str, np.ndarray]:
    neuron = AdExNeuron(dt=dt, integrator="rk4")
    v: list[float] = []
    w: list[float] = []
    spikes: list[int] = []
    for idx, current in enumerate(currents):
        if neuron.step(float(current)):
            spikes.append(idx)
        v.append(neuron.v)
        w.append(neuron.w)
    return {
        "v": np.asarray(v, dtype=np.float64),
        "w": np.asarray(w, dtype=np.float64),
        "spikes": np.asarray(spikes, dtype=np.uint64),
    }


@pytest.mark.parametrize(
    ("model", "dt", "currents", "reference_fn", "state_keys"),
    [
        (
            "SCIzhikevichNeuron",
            1.0,
            np.full(80, 10.0, dtype=np.float64),
            _python_izhikevich,
            ("v", "u"),
        ),
        (
            "HodgkinHuxleyNeuron",
            0.02,
            np.full(60, 10.0, dtype=np.float64),
            _python_hodgkin_huxley,
            ("v", "m", "h", "n"),
        ),
        (
            "AdExNeuron",
            0.2,
            np.full(250, 500.0, dtype=np.float64),
            _python_adex,
            ("v", "w"),
        ),
    ],
)
def test_rust_rk4_neuron_simulator_matches_python(
    model: str,
    dt: float,
    currents: np.ndarray,
    reference_fn: _ReferenceFn,
    state_keys: tuple[str, ...],
) -> None:
    """The Rust RK4 simulator follows the Python reference for each model and step size."""
    expected = reference_fn(currents, dt=dt)
    actual = _engine.py_rk4_neuron_simulate(model, currents, dt)

    assert actual["n_steps"] == len(currents)
    np.testing.assert_array_equal(np.asarray(actual["spikes"], dtype=np.uint64), expected["spikes"])
    for key in state_keys:
        np.testing.assert_allclose(np.asarray(actual[key]), expected[key], rtol=1e-10, atol=1e-10)


def test_rust_rk4_neuron_simulator_rejects_unknown_model() -> None:
    """An unknown model name is refused."""
    with pytest.raises(ValueError, match="unsupported RK4 neuron model"):
        _engine.py_rk4_neuron_simulate("unknown", np.ones(4, dtype=np.float64))


@pytest.mark.parametrize(
    ("currents", "dt", "match"),
    [
        (np.array([], dtype=np.float64), 1.0, "non-empty"),
        (np.array([np.nan], dtype=np.float64), 1.0, "finite"),
        (np.ones(4, dtype=np.float64), 0.0, "dt"),
        (np.ones(4, dtype=np.float64), np.nan, "dt"),
    ],
)
def test_rust_rk4_neuron_simulator_rejects_invalid_trace_or_dt(
    currents: np.ndarray, dt: float, match: str
) -> None:
    """An invalid current trace or step size is refused with the reason."""
    with pytest.raises(ValueError, match=match):
        _engine.py_rk4_neuron_simulate("izhikevich", currents, dt)


def test_rust_rk4_neuron_simulator_refuses_a_step_with_too_many_sub_steps() -> None:
    """A step whose sub-steps of one sample do not fit in 64 bits is refused instead of started."""
    reason = "^dt 1e-300 gives more sub-steps for one sample than 64 bits can count$"
    with pytest.raises(ValueError, match=reason):
        _engine.py_rk4_neuron_simulate("hodgkin_huxley", np.ones(1), 1e-300)
    assert _engine.py_rk4_neuron_simulate("izhikevich", np.ones(1), 1e-300)["v"][0] == -65.0


def test_rk4_neuron_simulator_is_reexported_when_available() -> None:
    """The engine package re-exports the RK4 simulator and lists it in __all__."""
    assert hasattr(_engine, "py_rk4_neuron_simulate")
    assert "py_rk4_neuron_simulate" in getattr(_engine, "__all__", [])
