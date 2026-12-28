# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Benda-Herz model against its equations and at the edges of its range

"""Hold the Python model to equations (8) and (45) of Benda and Herz (2003)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from sc_neurocore.neurons.models.benda_herz import BendaHerzNeuron
from sc_neurocore.neurons.models.sc_stochastic_rate_adaptation import (
    SCStochasticRateAdaptationNeuron,
)


def test_source_defaults_match_paper_example() -> None:
    """The example of the paper: gain 60 Hz, slope 0.1, at rest."""
    neuron = BendaHerzNeuron()
    assert neuron.onset_gain == 60.0
    assert neuron.adaptation_slope == 0.1
    assert neuron.a == neuron.phase == 0.0


def test_a_short_step_follows_both_equations() -> None:
    """At a = 2 and a current of 6 the rate is 60 * sqrt(4) = 120 Hz."""
    neuron = BendaHerzNeuron(a=2.0, dt=1.0e-6)
    assert neuron.step(6.0) == 0
    assert (neuron.a - 2.0) / 1.0e-6 == pytest.approx((0.1 * 120.0 - 2.0) / 100.0, rel=1e-6)
    assert neuron.phase / 1.0e-6 == pytest.approx(0.120, rel=1e-6)


def test_a_drive_below_the_rheobase_gives_no_rate() -> None:
    """The adaptation decays with its time constant and the phase stands still."""
    neuron = BendaHerzNeuron(a=1.0, phase=0.25, rheobase=2.0)
    for _ in range(1000):
        assert neuron.step(1.5) == 0
    assert neuron.phase == 0.25
    assert neuron.a == pytest.approx(math.exp(-1.0), rel=1e-9)


@pytest.mark.parametrize("drive", [1.0e-300, 1.0e-12, 1.0e-9, 1.0e-6, 5.6e-6, 1.0e-5, 1.0e-3])
def test_a_weak_drive_from_rest_is_no_error(drive: float) -> None:
    """The adaptation stays near the drive, one step above it at most; it was refused before."""
    neuron = BendaHerzNeuron()
    phase = 0.0
    for _ in range(2000):
        assert neuron.step(drive) == 0
        assert neuron.a >= 0.0
        assert neuron.phase >= phase
        phase = neuron.phase
        assert neuron.a <= drive + 0.1 / 100.0 * 0.1 * 60.0 * math.sqrt(drive)


def test_a_current_that_rises_from_zero_is_no_error() -> None:
    """A synaptic current passes through every small value on its way up."""
    neuron = BendaHerzNeuron()
    events = sum(neuron.step(1.0e-6 * step * step) for step in range(4000))
    assert events > 0
    assert neuron.a > 0.0


def test_phase_generator_is_deterministic_and_resets_exactly() -> None:
    """Two equal neurons fire in the same step, and the phase starts again at zero."""
    left = BendaHerzNeuron(phase=0.99, dt=1.0, adaptation_slope=0.0)
    right = BendaHerzNeuron(phase=0.99, dt=1.0, adaptation_slope=0.0)
    assert left.step(1.0) == right.step(1.0) == 1
    assert left.phase == right.phase == 0.0


def test_reset_returns_both_state_variables_to_zero() -> None:
    """The parameters stay."""
    neuron = BendaHerzNeuron(a=1.0, phase=0.5, onset_gain=70.0)
    neuron.reset()
    assert (neuron.a, neuron.phase, neuron.onset_gain) == (0.0, 0.0, 70.0)


@pytest.mark.parametrize(
    ("changed", "current", "message"),
    [
        ({}, math.nan, "current must be finite"),
        ({"a": 1.7e308, "adaptation_slope": 0.0}, -1.7e308, "effective current must be finite"),
        ({"onset_gain": 1.0e200}, 1.0e300, "onset rate must be finite"),
        (
            {"onset_gain": 1.0e150, "adaptation_slope": 1.0e10},
            1.0e300,
            "adaptation RK4 stage must be finite",
        ),
        ({"a": 1.0, "tau_a": 0.1, "dt": 0.3}, 0.0, "adaptation RK4 candidate must be finite"),
        ({"a": 0.5, "phase": 0.5, "onset_gain": 1.0e6, "dt": 1.0}, 1.0e6, "at most one spike"),
    ],
)
def test_a_refused_step_leaves_the_state(
    changed: dict[str, float], current: float, message: str
) -> None:
    """Each refusal names what left its range, and the neuron stands where it stood."""
    neuron = BendaHerzNeuron(**changed)
    before = (neuron.a, neuron.phase)
    with pytest.raises(ValueError, match=message):
        neuron.step(current)
    assert (neuron.a, neuron.phase) == before


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"a": -1.0}, "a must be finite and non-negative"),
        ({"a": math.inf}, "a must be finite and non-negative"),
        ({"phase": 1.0}, r"phase must be finite and within \[0, 1\)"),
        ({"onset_gain": 0.0}, "onset_gain must be finite and positive"),
        ({"tau_a": 0.0}, "tau_a must be finite and positive"),
        ({"dt": 0.0}, "dt must be finite and positive"),
        ({"rheobase": math.inf}, "rheobase must be finite"),
        ({"adaptation_slope": -0.1}, "adaptation_slope must be finite and non-negative"),
    ],
)
def test_source_rejects_invalid_configuration(changed: dict[str, Any], message: str) -> None:
    """The constructor names the argument."""
    with pytest.raises(ValueError, match=f"^{message}$"):
        BendaHerzNeuron(**changed)


def test_source_and_project_identities_are_distinct() -> None:
    """The stochastic model of the project is a class of its own, with a generator."""
    source = BendaHerzNeuron()
    project = SCStochasticRateAdaptationNeuron(seed=7)
    assert (type(source).__name__, type(project).__name__) == (
        "BendaHerzNeuron",
        "SCStochasticRateAdaptationNeuron",
    )
    assert not hasattr(source, "seed")
    assert hasattr(project, "seed")
