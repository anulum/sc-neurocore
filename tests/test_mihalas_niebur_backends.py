# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mihalas-Niebur five-runtime parity

"""Complete-state parity for the source Mihalas-Niebur batch surface."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest

from sc_neurocore.neurons.models import mihalas_niebur
from sc_neurocore.neurons.models.mihalas_niebur import MihalasNieburNeuron


def _run(
    backend: str,
    *,
    steps: int = 4000,
    current: float = 0.002,
    parameters: Mapping[str, float] | None = None,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], int, tuple[float, ...]]:
    neuron = MihalasNieburNeuron(**({} if parameters is None else parameters))
    trace, events = neuron.simulate(steps, current, backend=backend)
    return trace, events, (neuron.v, neuron.theta, neuron.i1, neuron.i2)


def _rust() -> bool:
    return mihalas_niebur._HAS_RUST


def _julia() -> bool:
    return mihalas_niebur._ensure_julia_loaded()


def _go() -> bool:
    return mihalas_niebur._ensure_go_loaded()


def _mojo() -> bool:
    return mihalas_niebur._ensure_mojo_loaded()


_EXACT: tuple[tuple[str, Callable[[], bool]], ...] = (
    ("rust", _rust),
    ("julia", _julia),
    ("go", _go),
)
_CURRENTS = (0.0, 0.0015, 0.002, 0.003)
_REGIMES: tuple[dict[str, float], ...] = (
    {},
    {"current_jump_1": 0.01, "current_jump_2": -0.0006},
    {
        "threshold_voltage_coupling": 0.03,
        "threshold_decay_rate": 0.01,
        "current_jump_1": 0.01,
        "current_jump_2": -0.0006,
    },
    {
        "current_decay_rate_1": 0.1,
        "current_decay_rate_2": 0.01,
        "current_retention_1": 0.25,
        "current_retention_2": 0.75,
        "current_jump_1": 0.004,
        "current_jump_2": -0.0002,
    },
)


@pytest.mark.parametrize("backend,available", _EXACT, ids=[name for name, _ in _EXACT])
@pytest.mark.parametrize("current", _CURRENTS)
def test_exact_backends_match_complete_default_state(
    backend: str, available: Callable[[], bool], current: float
) -> None:
    """Rust, Julia and Go give the trace, the events and the state of Python to the last bit."""
    if not available():
        pytest.skip(f"{backend} Mihalas-Niebur backend unavailable")
    reference = _run("python", current=current)
    observed = _run(backend, current=current)

    np.testing.assert_array_equal(observed[0], reference[0])
    assert observed[1:] == reference[1:]


@pytest.mark.parametrize("backend,available", _EXACT, ids=[name for name, _ in _EXACT])
@pytest.mark.parametrize(
    "parameters", _REGIMES, ids=("panel-c", "panel-m", "inhibitory", "event-map")
)
def test_exact_backends_match_source_parameter_regimes(
    backend: str,
    available: Callable[[], bool],
    parameters: dict[str, float],
) -> None:
    """They also do so in the parameter regimes of the publication and with a held input."""
    if not available():
        pytest.skip(f"{backend} Mihalas-Niebur backend unavailable")
    reference = _run("python", parameters=parameters)
    observed = _run(backend, parameters=parameters)

    np.testing.assert_array_equal(observed[0], reference[0])
    assert observed[1:] == reference[1:]


@pytest.mark.parametrize("current", _CURRENTS)
def test_mojo_is_event_exact_and_ulp_bounded(current: float) -> None:
    """Mojo gives the same events, and values that differ in the last places alone."""
    if not _mojo():
        pytest.skip("Mojo Mihalas-Niebur backend unavailable")
    reference = _run("python", steps=20_000, current=current)
    observed = _run("mojo", steps=20_000, current=current)

    np.testing.assert_allclose(observed[0], reference[0], rtol=0.0, atol=2e-15)
    assert observed[1] == reference[1]
    np.testing.assert_allclose(observed[2], reference[2], rtol=0.0, atol=2e-15)


def test_auto_dispatch_matches_explicit_python() -> None:
    """The backend that the model chooses itself computes what Python does."""
    reference = _run("python")
    observed = _run("auto")

    np.testing.assert_allclose(observed[0], reference[0], rtol=0.0, atol=2e-15)
    assert observed[1:] == reference[1:]


@pytest.mark.parametrize("steps", [-1, True, 1.5, (1 << 31)])
def test_invalid_step_count_is_rejected(steps: Any) -> None:
    """A negative, truthy, fractional or too large number of steps is refused by name."""
    with pytest.raises(ValueError, match="n_steps"):
        MihalasNieburNeuron().simulate(steps, 0.002)


def test_public_dispatch_rejects_invalid_backend_and_current() -> None:
    """An unknown backend and a current without a value are refused by name."""
    with pytest.raises(ValueError, match="backend"):
        MihalasNieburNeuron().simulate(1, backend="cuda")
    with pytest.raises(ValueError, match="current"):
        MihalasNieburNeuron().simulate(1, math.nan, backend="python")


@pytest.mark.parametrize("backend,available", (("go", _go), ("mojo", _mojo)))
def test_native_zero_step_preserves_state(backend: str, available: Callable[[], bool]) -> None:
    """A run of no steps gives an empty trace and changes nothing."""
    if not available():
        pytest.skip(f"{backend} Mihalas-Niebur backend unavailable")
    neuron = MihalasNieburNeuron(v=-0.06, theta=-0.04, i1=0.001, i2=-0.002)
    before = (neuron.v, neuron.theta, neuron.i1, neuron.i2)

    trace, events = neuron.simulate(0, 0.002, backend=backend)

    assert trace.size == 0
    assert events == 0
    assert (neuron.v, neuron.theta, neuron.i1, neuron.i2) == before
