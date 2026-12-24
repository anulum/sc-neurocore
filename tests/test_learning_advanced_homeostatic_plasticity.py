# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Steps of the homeostatic scaling

"""One step of the homeostatic scaling follows its equation and refuses unusable values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.learning.advanced import HomeostaticPlasticity
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection


@pytest.mark.parametrize(
    ("argument", "value", "error"),
    [
        ("target_rate", 0.0, ValueError),
        ("tau", 0.0, ValueError),
        ("dt", -1.0, ValueError),
        ("tau", math.nan, ValueError),
        ("tau", True, TypeError),
    ],
)
def test_unusable_arguments_are_refused_by_name(
    argument: str, value: float, error: type[Exception]
) -> None:
    """Every time constant and the target are positive numbers.

    Parameters
    ----------
    argument : str
        Name of the argument.
    value : float
        Value it is given.
    error : type[Exception]
        Error it raises.
    """
    with pytest.raises(error, match=argument):
        HomeostaticPlasticity(**{argument: value})


@pytest.mark.parametrize("spikes", [[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]])
def test_a_step_follows_the_equation(spikes: list[int]) -> None:
    """The average moves first, then every weight takes the same factor.

    Parameters
    ----------
    spikes : list[int]
        Spikes of the four target neurons in the step.
    """
    source, target = Population(StochasticLIFNeuron, n=3), Population(StochasticLIFNeuron, n=4)
    projections = [Projection(source, target, weight=w, probability=1.0) for w in (0.2, -0.4)]
    rule = HomeostaticPlasticity(target_rate=40.0, tau=100.0, dt=2.0)
    factor = rule.scale(np.array(spikes), projections)
    measured = 1000.0 * sum(spikes) / 4 / 2.0
    rate = measured + (40.0 - measured) * math.exp(-2.0 / 10.0)
    expected = math.exp(2.0 / 100.0 * (40.0 - rate) / max(40.0, rate))
    assert rule.rate == pytest.approx(rate)
    assert factor == pytest.approx(expected)
    np.testing.assert_allclose(projections[0].data, 0.2 * expected)
    np.testing.assert_allclose(projections[1].data, -0.4 * expected)


@pytest.mark.parametrize("spikes", [[], [math.nan], [[1, 0]]])
def test_unusable_spikes_are_refused(spikes: list[float]) -> None:
    """An empty, a non-finite and a two-dimensional vector change nothing.

    Parameters
    ----------
    spikes : list[float]
        Vector that is no set of spikes.
    """
    rule = HomeostaticPlasticity(target_rate=10.0)
    with pytest.raises(ValueError, match="spikes"):
        rule.scale(np.array(spikes), [])
    assert rule.rate == 10.0


class _Weights:
    """A projection of a caller's own, with the one attribute that ``update`` changes."""

    def __init__(self) -> None:
        self.data = np.ones(3)


class _OwnPopulation:
    """A population of a caller's own, with the two attributes that ``update`` of 4.3.0 read."""

    def __init__(self, voltages: object, *projections: object) -> None:
        self.voltages = np.array(voltages, dtype=np.float64)
        self._projections = projections


def _called(rule: HomeostaticPlasticity, population: object, calls: int) -> None:
    """Make the deprecated call a number of times and expect its warning each time."""
    for _ in range(calls):
        with pytest.warns(DeprecationWarning, match="attach"):
            rule.update(population)


def test_the_call_of_the_former_release_leaves_a_network_alone() -> None:
    """No population of the package names its projections, so nothing is scaled."""
    source, target = Population(StochasticLIFNeuron, n=3), Population(StochasticLIFNeuron, n=4)
    projection = Projection(source, target, weight=0.2, probability=1.0)
    _called(HomeostaticPlasticity(target_rate=40.0, tau=100.0), target, 2)
    assert np.all(projection.data == 0.2)


@pytest.mark.parametrize(
    ("voltages", "weight"),
    [
        ([1.0, 1.0, 0.0, 0.0], 0.9**20),
        ([[1.0, 0.0], [0.0, 1.0]], 0.9**20),
        ([0.0, 0.0, 0.0, 0.9], 1.0),
        ([], 1.0),
    ],
    ids=["half", "two-dimensional", "silent", "empty"],
)
def test_the_call_of_the_former_release_gives_its_numbers(voltages: object, weight: float) -> None:
    """Twenty calls of 4.3.0 with a target of 10 Hz end at these weights.

    Parameters
    ----------
    voltages : object
        Voltages of the population in every call.
    weight : float
        Weight after the calls; it was one before.
    """
    weights = _Weights()
    rule = HomeostaticPlasticity(target_rate=10.0, tau=1000.0)
    _called(rule, _OwnPopulation(voltages, object(), weights), 20)
    np.testing.assert_allclose(weights.data, weight, rtol=1e-12)
    assert rule.rate == 10.0


def test_the_former_rule_averages_over_its_calls_and_limits_the_factor() -> None:
    """After a call at 500 Hz the average falls with ``tau``; the factor ends at 1.1."""
    weights = _Weights()
    rule = HomeostaticPlasticity(target_rate=10.0, tau=1.0)
    _called(rule, _OwnPopulation([1.0, 0.0], weights), 1)
    expected = 0.9
    for call in range(1, 6):
        _called(rule, _OwnPopulation([0.0, 0.0], weights), 1)
        expected *= min(max(10.0 / (500.0 * math.exp(-call)), 0.9), 1.1)
        np.testing.assert_allclose(weights.data, expected, rtol=1e-12)
    assert 500.0 * math.exp(-5) < 10.0 / 1.1 < 500.0 * math.exp(-4)


def test_the_former_call_refuses_a_voltage_that_is_not_finite() -> None:
    """The weights stay as they are."""
    weights = _Weights()
    with (
        pytest.raises(ValueError, match="population voltages must contain only finite values"),
        pytest.warns(DeprecationWarning, match="attach"),
    ):
        HomeostaticPlasticity().update(_OwnPopulation([1.0, math.nan], weights))
    assert np.all(weights.data == 1.0)
