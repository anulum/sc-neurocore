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


class _NamesItsProjections(Population):
    """A population with the list that ``update`` of 4.3.0 looked for."""

    _projections: list[Projection] = []


def test_the_call_of_the_former_release_still_works() -> None:
    """It warns, leaves a network alone and scales what a caller's own population names."""
    source, target = (
        Population(StochasticLIFNeuron, n=3),
        _NamesItsProjections(StochasticLIFNeuron, n=4),
    )
    projection = Projection(source, target, weight=0.2, probability=1.0)
    rule = HomeostaticPlasticity(target_rate=40.0, tau=100.0)
    with pytest.warns(DeprecationWarning, match="attach"):
        rule.update(source)
    assert np.all(projection.data == 0.2)
    target._projections.append(projection)
    with pytest.warns(DeprecationWarning, match="attach"):
        rule.update(target)
    assert np.all(projection.data > 0.2)
