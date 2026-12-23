# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Attribution of an output neuron to the input spikes

"""The attribution of an output neuron to the input spikes by weight paths."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from sc_neurocore.explain import SpikeAttributor

ONE_STEP = np.ones((1, 3), dtype=np.int8)
FIRST = np.array([[1.0, 0.0, 2.0], [0.0, -4.0, 1.0]])
SECOND = np.array([[3.0, 0.0], [1.0, -2.0]])


def test_one_layer_gives_the_absolute_weights() -> None:
    """The scores are the row of the output neuron, scaled to a largest value of one."""
    result = SpikeAttributor().attribute(ONE_STEP, [FIRST], output_neuron=1)
    assert result.method == "spike_attribution"
    np.testing.assert_allclose(result.importance_map, [[0.0, 1.0, 0.25]])


@pytest.mark.parametrize(
    ("output_neuron", "expected"),
    [
        (0, [0.5, 0.0, 1.0]),  # 3 x (1, 0, 2)
        (1, [0.125, 1.0, 0.5]),  # 1 x (1, 0, 2) + 2 x (0, 4, 1)
    ],
)
def test_two_layers_follow_the_paths_of_the_output_neuron(
    output_neuron: int, expected: list[float]
) -> None:
    """Every output neuron has its own scores, and the later layer takes part in them."""
    result = SpikeAttributor().attribute(ONE_STEP, [FIRST, SECOND], output_neuron)
    np.testing.assert_allclose(result.importance_map, [expected])


def test_the_scores_are_the_sum_over_all_paths() -> None:
    """Three random layers of different width agree with the paths added one by one."""
    source = np.random.default_rng(11)
    layers = [source.normal(size=shape) for shape in ((5, 4), (3, 5), (2, 3))]
    by_hand = np.zeros(4)
    for first, second, begin in product(range(5), range(3), range(4)):
        path = layers[2][1, second] * layers[1][second, first] * layers[0][first, begin]
        by_hand[begin] += abs(path)
    spikes = np.ones((1, 4), dtype=np.int8)
    result = SpikeAttributor().attribute(spikes, layers, output_neuron=1)
    np.testing.assert_allclose(result.importance_map[0], by_hand / by_hand.max())


def test_an_earlier_spike_counts_less() -> None:
    """Each timestep between a spike and the last one multiplies its score by the decay."""
    spikes = np.zeros((10, 3), dtype=np.int8)
    spikes[[2, 8, 9], 2] = 1
    scores = SpikeAttributor(decay=0.5).attribute(spikes, [FIRST]).importance_map
    np.testing.assert_allclose(scores[[2, 8, 9], 2], [0.5**7, 0.5, 1.0])
    assert np.count_nonzero(scores) == 3


@pytest.mark.parametrize(
    ("spikes", "weights"),
    [
        (np.zeros((4, 3)), [FIRST]),
        (np.ones((4, 3)), [FIRST, np.zeros((2, 2))]),
        (np.zeros((0, 3)), [FIRST]),
    ],
    ids=["no spikes", "no path", "no timesteps"],
)
def test_nothing_is_important_without_a_spike_on_a_path(
    spikes: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    weights: list[np.ndarray[tuple[int, int], np.dtype[np.float64]]],
) -> None:
    """The map has the shape of the input and holds zeros only."""
    scores = SpikeAttributor().attribute(spikes, weights).importance_map
    assert scores.shape == spikes.shape
    assert not scores.any()


@pytest.mark.parametrize(
    ("weights", "output_neuron", "reason"),
    [
        ([], 0, "at least one"),
        ([np.ones(3)], 0, "matrices of shape"),
        ([FIRST.T], 0, r"weights\[0\] takes 2 inputs, but gets 3"),
        ([FIRST, FIRST], 0, r"weights\[1\] takes 3 inputs, but gets 2"),
        ([np.full((2, 3), np.nan)], 0, r"weights\[0\] holds a value that is not finite"),
        ([FIRST], 2, "output_neuron must be from 0 to 1"),
        ([FIRST], -1, "output_neuron must be from 0 to 1"),
    ],
)
def test_layers_that_form_no_network_are_refused(
    weights: list[np.ndarray[tuple[int, ...], np.dtype[np.float64]]],
    output_neuron: int,
    reason: str,
) -> None:
    """A shape, a value or an output neuron that does not fit is named."""
    with pytest.raises(ValueError, match=reason):
        SpikeAttributor().attribute(ONE_STEP, weights, output_neuron)


def test_spikes_without_a_time_axis_are_refused() -> None:
    """One vector does not say whether it runs over time or over neurons."""
    with pytest.raises(ValueError, match=r"shape \(T, N_input\)"):
        SpikeAttributor().attribute(np.ones(3), [FIRST])
